from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression, SGDRegressor, Ridge, Lasso, ElasticNet
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
    RFE,
    SelectFromModel,
    VarianceThreshold,
)
from sklearn.ensemble import VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor
from sklearn.preprocessing import (
    OneHotEncoder,
    LabelEncoder,
    OrdinalEncoder,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
)

from .config_manager import get_global_config_manager
from .dataset_manager import DatasetManager
from .graph_manager import GraphManager
from .gpu_utils import is_cuml_available
from .nodes import Connection, NodeDefinition, NodeInstance, NodeRegistry, NodeStatus, PortDirection
from .variable_store import VariableStore
from .expression_evaluator import ExpressionEvaluator
from .data_profiler import DataProfiler, ProfilerFindings
from .model_store import ModelStore
from .node_sdk import is_sdk_node, execute_sdk_node, get_sdk_metadata

# Try to import scipy for smoothing and transformations
try:
    from scipy.signal import savgol_filter
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import boxcox
    from scipy.stats import mstats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    savgol_filter = None
    gaussian_filter1d = None
    boxcox = None
    mstats = None

# Try to import GPU libraries
if is_cuml_available():
    try:
        import cuml  # type: ignore  # noqa: F401
        import cudf  # type: ignore  # noqa: F401
        CUML_IMPORTED = True
    except ImportError:
        CUML_IMPORTED = False
        cuml = None  # type: ignore[assignment, unused-ignore]
        cudf = None  # type: ignore[assignment, unused-ignore]
else:
    CUML_IMPORTED = False
    cuml = None  # type: ignore[assignment, unused-ignore]
    cudf = None  # type: ignore[assignment, unused-ignore]


@dataclass
class NodeExecutionResult:
    outputs: Dict[str, Any]


@dataclass
class GraphModel:
    nodes: Dict[str, NodeInstance]
    connections: List[Connection]
    comment_boxes: Dict[str, Dict[str, Any]]  # comment_id -> {name, color, node_ids, position}

    def __init__(self) -> None:
        self.nodes = {}
        self.connections = []
        self.comment_boxes = {}

    def add_node(self, instance: NodeInstance) -> None:
        self.nodes[instance.node_id] = instance

    def add_connection(self, connection: Connection) -> None:
        self.connections.append(connection)

    def remove_connection(self, connection: Connection) -> None:
        """Remove a connection from the graph model."""
        if connection in self.connections:
            self.connections.remove(connection)
    
    def add_comment_box(self, comment_id: str, name: str, color: str, position: Tuple[float, float], node_ids: List[str]) -> None:
        """Add a comment box to the graph model."""
        self.comment_boxes[comment_id] = {
            "name": name,
            "color": color,
            "position": position,
            "node_ids": node_ids.copy()
        }
    
    def remove_comment_box(self, comment_id: str) -> None:
        """Remove a comment box from the graph model."""
        self.comment_boxes.pop(comment_id, None)
    
    def update_comment_box(self, comment_id: str, **kwargs) -> None:
        """Update comment box properties."""
        if comment_id in self.comment_boxes:
            self.comment_boxes[comment_id].update(kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize graph to dictionary."""
        data = {
            "nodes": [],
            "connections": [],
            "comment_boxes": []
        }
        
        for node in self.nodes.values():
            data["nodes"].append({
                "node_id": node.node_id,
                "type_name": node.definition.type_name,
                "properties": node.properties,
                "position": node.position
            })
            
        for conn in self.connections:
            data["connections"].append({
                "source_node": conn.source_node,
                "source_port": conn.source_port,
                "target_node": conn.target_node,
                "target_port": conn.target_port,
                "joints": conn.joints  # Save joints for persistence
            })
        
        # Save comment boxes
        for comment_id, comment_data in self.comment_boxes.items():
            data["comment_boxes"].append({
                "comment_id": comment_id,
                "name": comment_data.get("name", "Comment"),
                "color": comment_data.get("color", "#6496FF"),
                "position": comment_data.get("position", (0.0, 0.0)),
                "node_ids": comment_data.get("node_ids", [])
            })
            
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any], registry) -> GraphModel:
        """Create graph from dictionary."""
        model = cls()
        
        # Load nodes
        for node_data in data.get("nodes", []):
            type_name = node_data["type_name"]
            definition = registry.get(type_name)
            if definition:
                instance = NodeInstance(
                    node_id=node_data["node_id"],
                    definition=definition,
                    properties=node_data.get("properties", {}),
                    position=tuple(node_data.get("position", (0, 0))),
                )
                model.add_node(instance)
                
        # Load connections
        for conn_data in data.get("connections", []):
            conn = Connection(
                source_node=conn_data["source_node"],
                source_port=conn_data["source_port"],
                target_node=conn_data["target_node"],
                target_port=conn_data["target_port"],
                joints=conn_data.get("joints", [])  # Load joints if present
            )
            model.add_connection(conn)
            
        # Load comment boxes
        for comment_data in data.get("comment_boxes", []):
            model.add_comment_box(
                comment_id=comment_data["comment_id"],
                name=comment_data["name"],
                color=comment_data["color"],
                position=tuple(comment_data["position"]),
                node_ids=comment_data.get("node_ids", [])
            )
            
        return model


@dataclass
class ExecutionOutcome:
    success: bool
    message: str
    metrics: Dict[str, Any] | None = None
    all_metrics: Dict[str, Dict[str, Any]] | None = None  # node_id -> metrics dict
    artifacts: Dict[str, Any] | None = None
    property_updates: Dict[str, Dict[str, Any]] | None = None  # node_id -> {prop_key: value} for UI sync after tune


class PipelineExecutor:
    """Simplified executor that understands a handful of node types."""

    def __init__(self, datasets: DatasetManager, registry: NodeRegistry, graph_manager: Optional[GraphManager] = None, model_store: Optional[ModelStore] = None) -> None:
        self.datasets = datasets
        self.registry = registry
        self.graph_manager = graph_manager
        self.model_store = model_store
        self.device: str = "cpu"  # "cpu" or "gpu"
        self.variable_store = VariableStore()
        self.expression_evaluator = ExpressionEvaluator(self.variable_store)
        # Pause/resume state
        self._paused = False
        self._pause_node_id: Optional[str] = None
        self._pause_state: Optional[Dict[str, Any]] = None
        self._resume_requested = False
        # Cancellation state (used for long-running training loops)
        self._cancel_requested = False
        # Spawn store: maps channel_id -> payload for wireless data passing
        self._spawn_store: Dict[str, Any] = {}
        # Executor dispatch map: type_name -> callable(instance, inputs, graph)
        # This replaces the large if-chain in _execute_node with an O(1) lookup
        # while preserving existing behavior via small wrapper lambdas.
        self._executors: Dict[
            str,
            Callable[[NodeInstance, Dict[str, Any], GraphModel], NodeExecutionResult | None],
        ] = {}
        self._register_builtin_executors()

    def _register_builtin_executors(self) -> None:
        """Initialize executor dispatch table for built-in node types.

        Each entry maps definition.type_name to a callable with signature
        (instance, inputs, graph) -> NodeExecutionResult | None.
        """
        execs: Dict[
            str,
            Callable[[NodeInstance, Dict[str, Any], GraphModel], NodeExecutionResult | None],
        ] = {}

        # Data & preprocessing nodes
        execs["dataset"] = lambda inst, inputs, graph: self._exec_dataset(inst)
        execs["builtin_dataset"] = lambda inst, inputs, graph: self._exec_builtin_dataset(inst)
        execs["builtin_dataset_dl"] = lambda inst, inputs, graph: self._exec_builtin_dataset(inst)
        execs["test_dataset"] = lambda inst, inputs, graph: self._exec_test_dataset(inst)
        execs["saved_model_ref"] = lambda inst, inputs, graph: self._exec_saved_model_ref(inst, inputs)
        execs["predict"] = lambda inst, inputs, graph: self._exec_predict(inputs, inst)
        execs["prediction_results"] = lambda inst, inputs, graph: self._exec_prediction_results(inputs, inst, graph)
        execs["save_dataset"] = lambda inst, inputs, graph: self._exec_save_dataset(inputs, inst)
        execs["data_cleaner"] = lambda inst, inputs, graph: self._exec_cleaner(inputs, inst)
        execs["outlier_treatment"] = lambda inst, inputs, graph: self._exec_outlier_treatment(inputs, inst)
        execs["distribution_transform"] = lambda inst, inputs, graph: self._exec_distribution_transform(inputs, inst)
        execs["categorical_normalize"] = lambda inst, inputs, graph: self._exec_categorical_normalize(inputs, inst)
        execs["rare_category_consolidation"] = lambda inst, inputs, graph: self._exec_rare_category_consolidation(inputs, inst)
        execs["categorical_encoding"] = lambda inst, inputs, graph: self._exec_categorical_encoding(inputs, inst)
        execs["feature_scaling"] = lambda inst, inputs, graph: self._exec_feature_scaling(inputs, inst)
        execs["drop_columns"] = lambda inst, inputs, graph: self._exec_drop_columns(inst, inputs)
        execs["select_columns"] = lambda inst, inputs, graph: self._exec_select_columns(inst, inputs)
        execs["train_test_split"] = lambda inst, inputs, graph: self._exec_split(inst, inputs)
        execs["data_split"] = lambda inst, inputs, graph: self._exec_data_split(inst, inputs)
        execs["combine_datasets"] = lambda inst, inputs, graph: self._exec_combine_datasets(inst, inputs)
        execs["schema_converter"] = lambda inst, inputs, graph: self._exec_schema_converter(inst, inputs)
        execs["spawn"] = lambda inst, inputs, graph: self._exec_spawn(inst, inputs)
        execs["data_balancer"] = lambda inst, inputs, graph: self._exec_balancer(inst, inputs)
        execs["data_profiler"] = lambda inst, inputs, graph: self._exec_data_profiler(inst, inputs)
        execs["feature_router"] = lambda inst, inputs, graph: self._exec_feature_router(inst, inputs)
        execs["console"] = lambda inst, inputs, graph: self._exec_console(inst, inputs)

        # Deep learning config nodes
        execs["dl_architecture"] = lambda inst, inputs, graph: self._exec_dl_architecture(inst)
        execs["dl_cnn_architecture"] = lambda inst, inputs, graph: self._exec_dl_cnn_architecture(inst)
        execs["image_dataset"] = lambda inst, inputs, graph: self._exec_image_dataset(inst)
        execs["dl_activation_config"] = lambda inst, inputs, graph: self._exec_dl_activation_config(inst, inputs)
        execs["dl_init_regularization"] = lambda inst, inputs, graph: self._exec_dl_init_regularization(inst, inputs)
        execs["dl_training_strategy"] = lambda inst, inputs, graph: self._exec_dl_training_strategy(inst, inputs)
        execs["dl_evaluation_inference"] = lambda inst, inputs, graph: self._exec_dl_evaluation_inference(inst, inputs)

        # Deep learning visualization nodes (no-op executors - they enable metric emission, no data processing)
        execs["dl_training_loss_graph"] = lambda inst, inputs, graph: NodeExecutionResult(outputs={})
        execs["dl_validation_loss_graph"] = lambda inst, inputs, graph: NodeExecutionResult(outputs={})
        execs["dl_gradient_norm_graph"] = lambda inst, inputs, graph: NodeExecutionResult(outputs={})

        # Classic ML models
        execs["random_forest"] = lambda inst, inputs, graph: self._exec_random_forest(inst, inputs)
        execs["polynomial_regression"] = lambda inst, inputs, graph: self._exec_polynomial_regression_compat(inst, inputs)
        execs["svm"] = lambda inst, inputs, graph: self._exec_svm(inst, inputs)
        execs["logistic_regression"] = lambda inst, inputs, graph: self._exec_logistic_regression(inst, inputs)
        execs["linear_regression"] = lambda inst, inputs, graph: self._exec_linear_regression(inst, inputs)
        execs["gradient_boosting"] = lambda inst, inputs, graph: self._exec_gradient_boosting(inst, inputs)
        execs["adaboost"] = lambda inst, inputs, graph: self._exec_adaboost(inst, inputs)
        execs["knn"] = lambda inst, inputs, graph: self._exec_knn(inst, inputs)
        execs["naive_bayes"] = lambda inst, inputs, graph: self._exec_naive_bayes(inst, inputs)
        execs["neural_network"] = lambda inst, inputs, graph: self._exec_neural_network(inst, inputs)
        execs["kmeans"] = lambda inst, inputs, graph: self._exec_kmeans(inst, inputs)

        # Metrics / comparison
        execs["metrics"] = lambda inst, inputs, graph: self._exec_metrics(inputs, inst, graph)
        execs["model_comparison"] = lambda inst, inputs, graph: self._exec_model_comparison(inst, inputs, graph)

        # Chart Renderer: collects plot_specs and registers with GraphManager
        execs["render_plot"] = lambda inst, inputs, graph: self._exec_render_plot(inst, inputs)
        # Histogram: outputs plot_spec
        execs["histogram"] = lambda inst, inputs, graph: self._exec_histogram(inst, inputs)
        # Visualization nodes (currently no-op)
        execs["scatter_plot"] = lambda inst, inputs, graph: self._exec_scatter_plot(inst, inputs)
        execs["feature_distribution"] = lambda inst, inputs, graph: self._exec_feature_distribution(inst, inputs)
        execs["correlation_heatmap"] = lambda inst, inputs, graph: self._exec_correlation_heatmap(inst, inputs)
        execs["box_plot"] = lambda inst, inputs, graph: self._exec_box_plot(inst, inputs)
        execs["line_plot"] = lambda inst, inputs, graph: self._exec_line_plot(inst, inputs)
        execs["roc_curve"] = lambda inst, inputs, graph: self._exec_roc_curve(inst, inputs)
        execs["pr_curve"] = lambda inst, inputs, graph: self._exec_pr_curve(inst, inputs)
        execs["confusion_matrix"] = lambda inst, inputs, graph: self._exec_confusion_matrix(inst, inputs)
        execs["residual_plot"] = lambda inst, inputs, graph: self._exec_residual_plot(inst, inputs)
        execs["prediction_vs_actual"] = lambda inst, inputs, graph: self._exec_prediction_vs_actual(inst, inputs)

        # Variables / logic
        execs["get_variable"] = lambda inst, inputs, graph: self._exec_get_variable(inst, inputs)
        execs["set_variable"] = lambda inst, inputs, graph: self._exec_set_variable(inst, inputs)
        execs["increment_variable"] = lambda inst, inputs, graph: self._exec_increment_variable(inst, inputs)
        execs["python_code"] = lambda inst, inputs, graph: self._exec_python_code(inst, inputs)
        execs["filter_rows"] = lambda inst, inputs, graph: self._exec_filter_rows(inst, inputs)
        execs["branch"] = lambda inst, inputs, graph: self._exec_branch(inst, inputs)
        execs["for_loop"] = lambda inst, inputs, graph: self._exec_for_loop(inst, inputs)

        # Data transformation / table ops
        execs["group_by"] = lambda inst, inputs, graph: self._exec_group_by(inst, inputs)
        execs["aggregate"] = lambda inst, inputs, graph: self._exec_aggregate(inst, inputs)
        execs["create_column"] = lambda inst, inputs, graph: self._exec_create_column(inst, inputs)
        execs["derived_expression"] = lambda inst, inputs, graph: self._exec_derived_expression(inst, inputs)
        execs["rename_columns"] = lambda inst, inputs, graph: self._exec_rename_columns(inst, inputs)
        execs["sort"] = lambda inst, inputs, graph: self._exec_sort(inst, inputs)
        execs["join_merge"] = lambda inst, inputs, graph: self._exec_join_merge(inst, inputs)
        execs["pivot"] = lambda inst, inputs, graph: self._exec_pivot(inst, inputs)

        # Hyperparameter search / CV
        execs["grid_search"] = lambda inst, inputs, graph: self._exec_grid_search(inst, inputs)
        execs["random_search"] = lambda inst, inputs, graph: self._exec_random_search(inst, inputs)
        execs["cross_validation"] = lambda inst, inputs, graph: self._exec_cross_validation(inst, inputs)
        execs["stratified_cv"] = lambda inst, inputs, graph: self._exec_stratified_cv(inst, inputs)
        execs["ensemble"] = lambda inst, inputs, graph: self._exec_ensemble(inst, inputs)

        # Advanced / proposed nodes
        execs["feature_encoder"] = lambda inst, inputs, graph: self._exec_feature_encoder(inst, inputs)
        execs["feature_selector"] = lambda inst, inputs, graph: self._exec_feature_selector(inst, inputs)
        execs["hyperparameter_tuner"] = lambda inst, inputs, graph: self._exec_hyperparameter_tuner(inst, inputs)
        execs["cross_validator"] = lambda inst, inputs, graph: self._exec_cross_validator(inst, inputs)
        execs["xgboost"] = lambda inst, inputs, graph: self._exec_xgboost(inst, inputs)
        execs["lightgbm"] = lambda inst, inputs, graph: self._exec_lightgbm(inst, inputs)
        execs["catboost"] = lambda inst, inputs, graph: self._exec_catboost(inst, inputs)
        execs["shap_explainer"] = lambda inst, inputs, graph: self._exec_shap_explainer(inst, inputs)
        execs["data_validator"] = lambda inst, inputs, graph: self._exec_data_validator(inst, inputs)
        execs["feature_selection"] = lambda inst, inputs, graph: self._exec_feature_selection(inst, inputs)

        # Production / control-flow nodes
        execs["try_catch"] = lambda inst, inputs, graph: self._exec_try_catch(inst, inputs)
        execs["retry"] = lambda inst, inputs, graph: self._exec_retry(inst, inputs)
        execs["validate"] = lambda inst, inputs, graph: self._exec_validate(inst, inputs)
        execs["log"] = lambda inst, inputs, graph: self._exec_log(inst, inputs)
        execs["inspect"] = lambda inst, inputs, graph: self._exec_inspect(inst, inputs)
        execs["statistics"] = lambda inst, inputs, graph: self._exec_statistics(inst, inputs)
        execs["breakpoint"] = lambda inst, inputs, graph: self._exec_breakpoint(inst, inputs)
        execs["extract"] = lambda inst, inputs, graph: self._exec_extract(inst, inputs)
        execs["file_io"] = lambda inst, inputs, graph: self._exec_file_io(inst, inputs)
        execs["database"] = lambda inst, inputs, graph: self._exec_database(inst, inputs)
        execs["api_call"] = lambda inst, inputs, graph: self._exec_api_call(inst, inputs)

        self._executors = execs

    def _exec_polynomial_regression_compat(
        self, instance: NodeInstance, inputs: Dict[str, Any]
    ) -> NodeExecutionResult:
        """Backward-compatibility wrapper for 'polynomial_regression' nodes.

        Historically these map to linear_regression with default degree 2.
        """
        if "degree" not in instance.properties:
            instance.properties["degree"] = "2"
        return self._exec_linear_regression(instance, inputs)

    def request_cancel(self) -> None:
        """Request cancellation of any currently running long operation (best-effort)."""
        self._cancel_requested = True

    def reset_cancel(self) -> None:
        """Reset cancellation flag before starting a new run."""
        self._cancel_requested = False

    def is_cancel_requested(self) -> bool:
        return bool(self._cancel_requested)

    def set_device(self, device: str) -> None:
        """Set the device for training (cpu or gpu)."""
        self.device = device.lower()
        if self.device not in ("cpu", "gpu"):
            self.device = "cpu"
        # If GPU requested but not available, fallback to CPU
        if self.device == "gpu" and not (CUML_IMPORTED and is_cuml_available()):
            self.device = "cpu"
    
    def _save_model_if_requested(self, instance: NodeInstance, model_payload: Dict[str, Any], default_name: str) -> None:
        """Save model to ModelStore if save_model property is checked."""
        if self.model_store is None:
            return
        
        save_model = instance.properties.get("save_model", "false").lower() == "true"
        if not save_model:
            return
        
        # Extract information from model_payload
        estimator = model_payload.get("estimator")
        if estimator is None:
            return
        
        algorithm = model_payload.get("algorithm", default_name)
        problem_type = model_payload.get("problem_type", "unknown")
        dataset_id = model_payload.get("dataset_id")
        dataset_name = model_payload.get("dataset_name", "Unknown Dataset")
        raw_schema = model_payload.get("raw_schema", [])
        encoded_columns = model_payload.get("encoded_columns", [])
        preprocessors = model_payload.get("preprocessors", [])
        
        # Generate model name from node display name and algorithm
        model_name = f"{instance.get_display_name()} - {algorithm}"
        
        try:
            self.model_store.save_model(
                name=model_name,
                algorithm=algorithm,
                problem_type=problem_type,
                dataset_id=dataset_id,
                dataset_name=dataset_name,
                raw_schema=raw_schema,
                encoded_columns=encoded_columns,
                estimator=estimator,
                preprocessors=preprocessors,
            )
        except Exception as e:
            # Silently fail - don't break the pipeline if saving fails
            pass
    
    def _convert_to_gpu(self, data: pd.DataFrame | pd.Series) -> Any:
        """Convert pandas DataFrame/Series to cuDF if GPU is enabled."""
        if self.device == "gpu" and CUML_IMPORTED and cudf is not None:
            if isinstance(data, pd.DataFrame):
                return cudf.from_pandas(data)
            elif isinstance(data, pd.Series):
                return cudf.Series(data)
        return data
    
    def _convert_to_cpu(self, data: Any) -> pd.DataFrame | pd.Series:
        """Convert cuDF DataFrame/Series back to pandas if needed."""
        if CUML_IMPORTED and cudf is not None:
            if hasattr(data, 'to_pandas'):  # cuDF DataFrame/Series
                return data.to_pandas()
        return data

    def run(
        self, 
        graph: GraphModel,
        status_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        node_start_callback: Optional[Callable[[str], None]] = None,
        node_finish_callback: Optional[Callable[[str, bool], None]] = None
    ) -> ExecutionOutcome:
        # Reset state for new pipeline execution
        self.variable_store.clear()
        self._spawn_store.clear()
        self._paused = False  # Reset pause state for fresh run
        self._pause_state = None
        self._pause_node_id = None
        self._pending_property_updates: Dict[str, Dict[str, Any]] = {}
        
        try:
            ordered_nodes = self._topological_sort(graph)
        except ValueError as exc:
            return ExecutionOutcome(False, str(exc))

        port_values: Dict[Tuple[str, str], Any] = {}
        artifacts: Dict[str, Any] = {}
        all_metrics: Dict[str, Dict[str, Any]] = {}
        model_nodes: Dict[str, NodeInstance] = {}  # Track all model nodes
        prediction_results: Dict[str, Dict[str, Any]] = {}  # Track predictions on custom datasets
        
        # Store port_values for access in _exec_metrics
        self._current_port_values = port_values
        self._current_graph = graph
        
        skipped_nodes = set()
        total_nodes = len(ordered_nodes)
        for i, node_id in enumerate(ordered_nodes):
            instance = graph.nodes[node_id]
            
            # Check if node is paused using proper state-driven property
            is_paused = instance.is_paused
            
            # Check if any input source was skipped (dependency propagation)
            input_skipped = False
            if not is_paused:
                for connection in graph.connections:
                    if connection.target_node == node_id:
                        if connection.source_node in skipped_nodes:
                            input_skipped = True
                            break
            
            if is_paused or input_skipped:
                skipped_nodes.add(node_id)
                # Set proper status for visualization
                if is_paused:
                    instance.status = NodeStatus.PAUSED
                    reason = "paused"
                else:
                    instance.status = NodeStatus.SKIPPED
                    reason = "upstream dependency paused"
                    
                if status_callback:
                    status_callback(f"Skipping node {i+1}/{total_nodes} ({reason}): {instance.definition.display_name}")
                if progress_callback:
                    progress_callback(i, total_nodes)
                if node_start_callback:
                    node_start_callback(node_id)
                if node_finish_callback:
                    node_finish_callback(node_id, True)  # Mark as "success" but skipped
                continue  # Skip execution
            
            if status_callback:
                status_callback(f"Running node {i+1}/{total_nodes}: {instance.definition.display_name}")
            if progress_callback:
                progress_callback(i, total_nodes)
            if node_start_callback:
                node_start_callback(node_id)
                
            try:
                inputs = self._collect_inputs(graph, port_values, node_id)
                result = self._execute_node(instance, inputs, graph)
                
                if result is None:
                    if node_finish_callback:
                        node_finish_callback(node_id, False)
                    return ExecutionOutcome(False, f"Unsupported node: {instance.definition.display_name}")
                
                # Store outputs in port_values FIRST (before checking pause)
                for port_name, value in result.outputs.items():
                    port_values[(node_id, port_name)] = value
                
                # Check if breakpoint paused execution
                if instance.definition.type_name == "breakpoint" and self._paused:
                    # Store pause state (with outputs already in port_values)
                    self._pause_state = {
                        "current_node_index": i,
                        "port_values": port_values.copy(),
                        "node_id": node_id
                    }
                    if status_callback:
                        status_callback(f"Pipeline paused at breakpoint: {instance.definition.display_name}")
                    if node_finish_callback:
                        node_finish_callback(node_id, True)  # Mark breakpoint as successful
                    # Return special outcome indicating pause
                    return ExecutionOutcome(False, "Pipeline paused at breakpoint")
                    
                # Store console output in node properties for UI display
                if instance.definition.type_name in ("console", "log", "inspect", "statistics", "extract") and "console_output" in result.outputs:
                    instance.properties["_console_output"] = result.outputs["console_output"]
                    
                if node_finish_callback:
                    node_finish_callback(node_id, True)
                    
            except Exception as exc:
                if node_finish_callback:
                    node_finish_callback(node_id, False)
                exc_type = type(exc).__name__
                exc_msg = str(exc)
                detail = f"{exc_type}: {exc_msg}" if exc_msg else exc_type
                return ExecutionOutcome(False, f"Error in node '{instance.definition.display_name}': {detail}")

            model_types = {
                "random_forest", "linear_regression", "svm", "logistic_regression",
                "gradient_boosting", "adaboost", "knn",
                "naive_bayes", "kmeans", "xgboost"
            }
            
            # Check if this node is a model node (either standard or custom SDK)
            is_model_node = instance.definition.type_name in model_types
            
            if not is_model_node and is_sdk_node(instance.definition):
                # Check if SDK node outputs a model
                metadata = get_sdk_metadata(instance.definition)
                if metadata:
                    # Check if any output is of type "model"
                    outputs = metadata.get("outputs", {})
                    if any(out.type == "model" for out in outputs.values()):
                        is_model_node = True

            if is_model_node and "model" in result.outputs:
                model_payload = result.outputs["model"]
                # Add node_id and algorithm name to model payload for tracking
                if isinstance(model_payload, dict):
                    model_payload = model_payload.copy()
                    model_payload["node_id"] = node_id
                    model_payload["algorithm"] = instance.definition.display_name
                    # Update port_values with enriched payload
                    port_values[(node_id, "model")] = model_payload
                artifacts["model_payload"] = model_payload
                model_nodes[node_id] = instance  # Track this model node
                
                # Track predictions on custom datasets (not from train_test_split)
                # This captures predictions made during training on test data
                # We'll track all predictions, but mark custom ones differently
                if isinstance(model_payload, dict) and "y_pred" in model_payload:
                    test_input = inputs.get("test")
                    train_input = inputs.get("train")
                    
                    # Check if test data is from a different source than training (custom dataset)
                    is_custom = False
                    dataset_name = "Test Data"
                    dataset_source = None
                    
                    if test_input and isinstance(test_input, dict):
                        test_dataset_id = test_input.get("dataset_id")
                        test_dataset_name = test_input.get("dataset_name")
                        
                        if train_input and isinstance(train_input, dict):
                            train_dataset_id = train_input.get("dataset_id")
                            # If test dataset is different from train, it's a custom prediction
                            if test_dataset_id and train_dataset_id and test_dataset_id != train_dataset_id:
                                is_custom = True
                                dataset_name = test_dataset_name or "Custom Dataset"
                                dataset_source = test_dataset_id
                            elif test_dataset_name:
                                dataset_name = test_dataset_name
                                dataset_source = test_dataset_id
                        else:
                            # No train input means this is a pure prediction scenario
                            is_custom = True
                            dataset_name = test_dataset_name or "Custom Dataset"
                            dataset_source = test_dataset_id
                    
                    # Track predictions (both training test and custom)
                    y_pred = model_payload.get("y_pred")
                    X_test = model_payload.get("X_test")
                    if y_pred is not None and X_test is not None:
                        # Only track custom predictions separately, training test predictions are already in metrics
                        if is_custom:
                            prediction_key = f"{node_id}_predictions_{dataset_source or 'custom'}"
                            prediction_results[prediction_key] = {
                                "model_name": instance.definition.display_name,
                                "node_id": node_id,
                                "problem_type": model_payload.get("problem_type", "unknown"),
                                "dataset_name": dataset_name,
                                "dataset_id": dataset_source,
                                "predictions": y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred),
                                "input_features": X_test.tolist() if hasattr(X_test, 'tolist') and hasattr(X_test, 'shape') and len(X_test.shape) <= 2 else None,
                                "is_custom_prediction": True,  # Marker to distinguish from training metrics
                            }
            if instance.definition.type_name == "metrics":
                metrics_result = port_values.get((node_id, "all_models"))
                if metrics_result and isinstance(metrics_result, dict):
                    # metrics_result is a dict of {node_id: metrics_dict}
                    for model_node_id, model_metrics in metrics_result.items():
                        all_metrics[model_node_id] = model_metrics
                else:
                    # Fallback: single model result
                    metrics_result = port_values.get((node_id, "results"))
                    if isinstance(metrics_result, dict):
                        model_node_id = metrics_result.get("node_id", node_id)
                        all_metrics[model_node_id] = metrics_result
        
        # Generate metrics for models without metrics nodes
        for model_node_id, model_instance in model_nodes.items():
            if not any(metrics_id for metrics_id in all_metrics.keys() if self._find_source_model_node(graph, metrics_id) == model_node_id):
                # This model doesn't have a metrics node, auto-generate metrics
                model_output = port_values.get((model_node_id, "model"))
                if model_output and isinstance(model_output, dict):
                    metrics_result = self._auto_generate_metrics(model_output, graph, model_node_id)
                    if metrics_result:
                        all_metrics[f"{model_node_id}_auto"] = metrics_result
        
        # Auto-generate graphs for graph nodes connected to models
        graph_node_types = {
            "scatter_plot", "feature_distribution", "correlation_heatmap", "box_plot", "line_plot"
        }
        for node_id in ordered_nodes:
            instance = graph.nodes[node_id]
            if instance.definition.type_name in graph_node_types:
                # Check if this graph node is connected to a model output
                is_connected_to_model = False
                for connection in graph.connections:
                    if connection.target_node == node_id:
                        source_node = graph.nodes.get(connection.source_node)
                        if source_node and source_node.definition.type_name in model_types:
                            is_connected_to_model = True
                            break
                
                # Auto-generate if connected to model, otherwise skip (manual generation)
                if is_connected_to_model and self.graph_manager:
                    try:
                        inputs = self._collect_inputs(graph, port_values, node_id)
                        result = self._execute_node(instance, inputs, graph)
                        if result and "graph_output" in result.outputs:
                            graph_id = result.outputs["graph_output"]
                            if graph_id:
                                # Graph was generated and stored successfully
                                pass
                    except Exception as e:  # noqa: BLE001
                        # Log error but don't fail the entire pipeline
                        import traceback
                        print(f"Warning: Failed to auto-generate graph for node {node_id}: {e}")
                        if __debug__:
                            traceback.print_exc()

        # Collect predictions from prediction_results nodes
        for node_id in ordered_nodes:
            instance = graph.nodes[node_id]
            if instance.definition.type_name == "prediction_results":
                pred_payload = port_values.get((node_id, "predictions"))
                if pred_payload and isinstance(pred_payload, dict):
                    # Create a unique key for this prediction result
                    model_node_id = pred_payload.get("node_id", node_id)
                    dataset_id = pred_payload.get("dataset_id", "custom")
                    pred_key = f"{model_node_id}_predictions_{dataset_id}"
                    # Only add if not already present (don't overwrite training metrics)
                    if pred_key not in all_metrics:
                        all_metrics[pred_key] = pred_payload
        
        # Merge prediction results into all_metrics (safely, without overwriting training metrics)
        for pred_key, pred_data in prediction_results.items():
            # Only add if not already present (don't overwrite training metrics)
            if pred_key not in all_metrics:
                all_metrics[pred_key] = pred_data
        
        # Get first metrics for backward compatibility
        first_metrics_key = self._find_metrics_output_key(graph)
        metrics = port_values.get(first_metrics_key) if first_metrics_key else None
        
        pu = self._pending_property_updates if self._pending_property_updates else None
        if isinstance(metrics, dict) or all_metrics:
            return ExecutionOutcome(True, "Training complete", metrics, all_metrics if all_metrics else None, artifacts or None, pu)
        return ExecutionOutcome(True, "Pipeline executed", None, None, artifacts or None, pu)

    def _find_source_model_node(self, graph: GraphModel, metrics_node_id: str) -> str | None:
        """Find the model node that feeds into this metrics node."""
        for connection in graph.connections:
            if connection.target_node == metrics_node_id and connection.target_port == "model":
                source_node = graph.nodes.get(connection.source_node)
                if source_node and source_node.definition.type_name != "metrics":
                    return connection.source_node
        return None

    def _find_metrics_output_key(self, graph: GraphModel) -> Tuple[str, str] | None:
        for node in graph.nodes.values():
            if node.definition.type_name == "metrics":
                return (node.node_id, "results")
        return None



    def _auto_generate_metrics(self, model_payload: Dict[str, Any], graph: GraphModel, model_node_id: str) -> Dict[str, Any] | None:
        """Auto-generate metrics for a model that doesn't have a metrics node."""
        try:
            # Check for explicitly provided metrics (custom nodes might provide them)
            if "metrics" in model_payload:
                return model_payload["metrics"]
                
            y_true = model_payload.get("y_true")
            y_pred = model_payload.get("y_pred")
            
            # Allow custom nodes to provide metrics without y_true/y_pred
            if y_true is None and y_pred is None:
                return None
            
            problem_type = model_payload.get("problem_type", "classification")
            model_name = graph.nodes.get(model_node_id).definition.display_name if model_node_id in graph.nodes else "Model"
            
            if problem_type == "clustering":
                # For clustering, try to calculate silhouette score if X is available
                metrics = {
                    "problem_type": "clustering",
                    "model_name": model_name,
                }
                
                # Try to get X (features)
                X_test = model_payload.get("X_test")
                if X_test is not None and y_pred is not None:
                    try:
                        score = silhouette_score(X_test, y_pred)
                        metrics["silhouette_score"] = float(score)
                    except Exception:
                        metrics["silhouette_score"] = None
                        
                # Add cluster counts
                try:
                    unique, counts = np.unique(y_pred, return_counts=True)
                    metrics["cluster_distribution"] = dict(zip(map(str, unique), map(int, counts)))
                except Exception:
                    pass
                    
                return metrics
                
            elif problem_type == "regression":
                if y_true is None or y_pred is None:
                    return None
                return {
                    "problem_type": "regression",
                    "mae": float(mean_absolute_error(y_true, y_pred)),
                    "mse": float(mean_squared_error(y_true, y_pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                    "r2": float(r2_score(y_true, y_pred)),
                    "model_name": model_name,
                }
            else:
                if y_true is None or y_pred is None:
                    return None
                cm = confusion_matrix(y_true, y_pred)
                report_dict = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
                return {
                    "problem_type": "classification",
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "report": report_dict,
                    "report_text": classification_report(y_true, y_pred, zero_division=0),
                    "confusion_matrix": cm.tolist(),
                    "labels": list(report_dict.keys()),
                    "model_name": model_name,
                }
        except Exception:  # noqa: BLE001
            return None

    def _collect_inputs(
        self,
        graph: GraphModel,
        port_values: Dict[Tuple[str, str], Any],
        node_id: str,
    ) -> Dict[str, Any]:
        inputs: Dict[str, Any] = {}
        instance = graph.nodes.get(node_id)
        
        # For metrics, model_comparison, and ROC/PR curve nodes, collect all model inputs as a list
        if instance and instance.definition.type_name in ("metrics", "model_comparison", "roc_curve", "pr_curve"):
            model_inputs = []
            test_data = None
            for connection in graph.connections:
                if connection.target_node != node_id:
                    continue
                key = (connection.source_node, connection.source_port)
                if key in port_values:
                    value = port_values[key]
                    if connection.target_port == "model" or connection.source_port == "model":
                        model_inputs.append(value)
                    elif connection.target_port == "test_data":
                        test_data = value
            if model_inputs:
                inputs["models"] = model_inputs
            if test_data is not None:
                inputs["test_data"] = test_data
        elif instance and instance.definition.type_name == "render_plot":
            # Collect all plot_spec inputs into a list (multiple viz nodes can connect)
            plot_specs = []
            for connection in graph.connections:
                if connection.target_node != node_id or connection.target_port != "plot_spec":
                    continue
                key = (connection.source_node, connection.source_port)
                if key in port_values:
                    value = port_values[key]
                    if value is not None and isinstance(value, dict) and value.get("plot_type"):
                        plot_specs.append(value)
            if plot_specs:
                inputs["plot_spec"] = plot_specs
        else:
            # Standard input collection - support multiple connections to same port (Blender-style)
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
            
            # Second pass: merge values if multiple connections
            for port_name, values in port_collections.items():
                if len(values) == 1:
                    # Single connection - use value directly
                    inputs[port_name] = values[0]
                else:
                    # For specific nodes, keep raw list (custom merge logic)
                    if instance and instance.definition.type_name == "data_split" and instance.properties.get("merge_mode", "false") == "true":
                        inputs[port_name] = values
                    elif instance and instance.definition.type_name == "combine_datasets":
                        inputs[port_name] = values
                    else:
                        # Multiple connections - merge/combine values
                        inputs[port_name] = self._merge_multi_inputs(values, port_name)
        return inputs
    
    def _merge_multi_inputs(self, values: list, port_name: str) -> Any:
        """Merge multiple input values into one.
        
        - DataFrames: Concatenate rows (like rbind)
        - Dicts with 'data' key (payload format): Merge the DataFrames
        - Lists: Flatten into single list
        - Other: Return as list
        """
        if not values:
            return None
        
        # Check if all values are DataFrame payloads (dict with 'data' key)
        if all(isinstance(v, dict) and "data" in v for v in values):
            # Merge DataFrame payloads
            dfs = [v["data"] for v in values if isinstance(v.get("data"), pd.DataFrame)]
            if dfs:
                merged_df = pd.concat(dfs, ignore_index=True)
                # Use first payload as template for metadata
                result = values[0].copy()
                result["data"] = merged_df
                result["_merged_from"] = len(values)  # Track that this was merged
                return result
        
        # Check if all values are DataFrames directly
        if all(isinstance(v, pd.DataFrame) for v in values):
            return pd.concat(values, ignore_index=True)
        
        # Check if all values are lists - flatten them
        if all(isinstance(v, list) for v in values):
            flattened = []
            for v in values:
                flattened.extend(v)
            return flattened
        
        # Default: return as list
        return values

    def _topological_sort(self, graph: GraphModel) -> List[str]:
        incoming_count: Dict[str, int] = {node_id: 0 for node_id in graph.nodes}
        for connection in graph.connections:
            incoming_count[connection.target_node] = incoming_count.get(connection.target_node, 0) + 1

        ready = [node_id for node_id, count in incoming_count.items() if count == 0]
        ordered: List[str] = []

        while ready:
            node_id = ready.pop()
            ordered.append(node_id)
            for connection in list(graph.connections):
                if connection.source_node == node_id:
                    incoming_count[connection.target_node] -= 1
                    if incoming_count[connection.target_node] == 0:
                        ready.append(connection.target_node)

        if len(ordered) != len(graph.nodes):
            raise ValueError("Cycle detected in graph")
        return ordered

    def _execute_node(self, instance: NodeInstance, inputs: Dict[str, Any], graph: GraphModel) -> NodeExecutionResult | None:
        # First check if it's an SDK node (Node SDK) or sdk_* type
        type_name = instance.definition.type_name
        if is_sdk_node(instance.definition) or type_name.startswith("sdk_"):
            return self._exec_sdk_node(instance, inputs)

        # Fast-path dispatch via executor map
        executor = self._executors.get(type_name)
        if executor is not None:
            return executor(instance, inputs, graph)

        # Unknown node type
        return None

    # Node executors -----------------------------------------------------

    def _exec_sdk_node(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute an SDK node using the Node SDK runtime."""
        from .node_sdk.runtime import execute_sdk_node
        
        success, outputs, error_message = execute_sdk_node(instance, inputs)
        
        if not success:
            raise ValueError(error_message or "SDK node execution failed")
        
        return NodeExecutionResult(outputs=outputs or {})

    def _exec_dataset(self, instance: NodeInstance) -> NodeExecutionResult:
        dataset_id = instance.properties.get("dataset_id")
        if not dataset_id:
            raise ValueError("Dataset node missing dataset reference")
        ref = self.datasets.get_dataset(dataset_id)
        if ref is None:
            raise ValueError("Dataset not found")
        
        # Apply row_limit: 0 = all rows; otherwise truncate to at most that many rows
        row_limit = int(instance.properties.get("row_limit", "0") or 0)
        if row_limit > 0:
            n_rows = len(ref.dataframe)
            n_take = min(row_limit, n_rows)
            df_out = ref.dataframe.iloc[:n_take].copy()
        else:
            df_out = ref.dataframe.copy()
        
        # No auto-inference of target - only use explicitly set target column
        target_column = instance.properties.get("target_column") or None
        
        # If target is present, drop it from feature frame for schema
        if target_column and target_column in df_out.columns:
            feature_frame = df_out.drop(columns=[target_column], errors="ignore").copy()
        else:
            feature_frame = df_out.copy()
            
        raw_schema = []
        for column in feature_frame.columns:
            series = feature_frame[column]
            is_numeric = pd.api.types.is_numeric_dtype(series)
            entry = {
                "name": column,
                "kind": "numeric" if is_numeric else "categorical",
                "dtype": str(series.dtype),
            }
            if not is_numeric:
                entry["options"] = [str(value) for value in series.dropna().unique()[:50]]
            raw_schema.append(entry)
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_out,
                    "target": target_column,
                    "problem_type": ref.problem_type,
                    "dataset_id": dataset_id,
                    "dataset_name": ref.name,
                    "raw_schema": raw_schema,
                    "preprocessors": [],
                }
            }
        )

    # Tabular-only in ML; DL tab gets tabular + mnist (and future image datasets) via builtin_dataset_dl
    _BUILTIN_DATASETS_TABULAR = ("iris", "wine", "breast_cancer", "digits")
    _BUILTIN_DATASETS_DL_EXTRA = ("mnist",)  # DL-only: MNIST (flattened); add mnist_images later for CNN

    def _exec_builtin_dataset(self, instance: NodeInstance) -> NodeExecutionResult:
        """Load a preloaded (built-in) dataset. ML: tabular only. DL (builtin_dataset_dl): tabular + MNIST."""
        from sklearn import datasets as sk_datasets

        dataset_name = (instance.properties.get("dataset_name") or "iris").strip().lower()
        is_dl = instance.definition.type_name == "builtin_dataset_dl"
        allowed = set(self._BUILTIN_DATASETS_TABULAR) | set(self._BUILTIN_DATASETS_DL_EXTRA)
        if dataset_name not in allowed:
            raise ValueError(
                f"Unknown or unsupported built-in dataset '{dataset_name}'. "
                f"Allowed: {sorted(allowed)}."
            )

        if dataset_name == "iris":
            bunch = sk_datasets.load_iris()
        elif dataset_name == "wine":
            bunch = sk_datasets.load_wine()
        elif dataset_name == "breast_cancer":
            bunch = sk_datasets.load_breast_cancer()
        elif dataset_name == "digits":
            bunch = sk_datasets.load_digits()
        elif dataset_name == "mnist":
            # DL tab only: MNIST 784 (flattened); first run may download via sklearn
            try:
                bunch = sk_datasets.fetch_openml("mnist_784", version=1, as_frame=False)
            except Exception as e:
                raise ValueError(
                    "MNIST download failed (requires internet first time). "
                    "If offline, use another dataset or ensure scikit-learn can reach OpenML."
                ) from e
            data = np.array(bunch.data)
            target = np.array(bunch.target).astype(int)
            X = pd.DataFrame(data, columns=[f"pixel_{i}" for i in range(data.shape[1])])
            y = pd.Series(target, name="target")
            df = pd.concat([X, y], axis=1)
            raw_schema = [{"name": c, "kind": "numeric", "dtype": str(df[c].dtype)} for c in df.columns]
            return NodeExecutionResult(
                outputs={
                    "dataframe": {
                        "data": df,
                        "target": "target",
                        "problem_type": "classification",
                        "dataset_id": "builtin:mnist",
                        "dataset_name": "mnist",
                        "raw_schema": raw_schema,
                        "preprocessors": [],
                        "image_mode": True,
                        "image_size": (28, 28),
                        "channels": 1,
                    }
                }
            )
        else:
            raise ValueError(f"Built-in dataset '{dataset_name}' not implemented yet.")

        X = pd.DataFrame(bunch.data, columns=bunch.feature_names if hasattr(bunch, "feature_names") else [f"f{i}" for i in range(bunch.data.shape[1])])
        y = pd.Series(bunch.target, name="target")
        df = pd.concat([X, y], axis=1)

        raw_schema = []
        for col in X.columns:
            raw_schema.append({
                "name": col,
                "kind": "numeric",
                "dtype": str(X[col].dtype),
            })
        raw_schema.append({"name": "target", "kind": "categorical", "dtype": str(y.dtype)})

        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": "target",
                    "problem_type": "classification",
                    "dataset_id": f"builtin:{dataset_name}",
                    "dataset_name": dataset_name,
                    "raw_schema": raw_schema,
                    "preprocessors": [],
                }
            }
        )

    # _infer_target removed as per user request for manual selection

    def _exec_cleaner(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Imputation/cleaning. Leakage-free when train and test are connected: fill values from train only, applied to both."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is not None and test_payload is not None:
            return self._exec_cleaner_train_test(train_payload, test_payload, instance)

        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Data Cleaner requires dataframe input or train and test inputs")
        df: pd.DataFrame = payload["data"].copy()
        strategy = (instance.properties.get("strategy") or "auto").lower()
        fill_value = instance.properties.get("fill_value", "")

        if strategy == "drop_rows":
            df = df.dropna()
        else:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            non_numeric_cols = [col for col in df.columns if col not in numeric_cols]

            if strategy in ("auto", "mean"):
                if len(numeric_cols):
                    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
                if strategy == "auto":
                    for col in non_numeric_cols:
                        if df[col].isna().any():
                            mode = df[col].mode(dropna=True)
                            if not mode.empty:
                                df[col] = df[col].fillna(mode.iloc[0])
                            else:
                                df[col] = df[col].fillna("")
            elif strategy == "median":
                if len(numeric_cols):
                    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            elif strategy == "mode":
                for col in df.columns:
                    if df[col].isna().any():
                        mode = df[col].mode(dropna=True)
                        if not mode.empty:
                            df[col] = df[col].fillna(mode.iloc[0])
                        else:
                            df[col] = df[col].fillna("")
            elif strategy == "constant":
                df = df.fillna(fill_value)
            else:
                raise ValueError(f"Unknown cleaning strategy: {strategy}")

        logging.getLogger(__name__).warning(
            "Data Cleaner received a single dataframe. Imputation (mean/median/mode) is learned from it. "
            "If this data is later split into train/test, that causes data leakage. "
            "For leakage-free pipelines: connect Train/Test Split outputs to this node's train and test inputs."
        )
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": payload["target"],
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_cleaner_train_test(
        self, train_payload: Dict[str, Any], test_payload: Dict[str, Any], instance: NodeInstance
    ) -> NodeExecutionResult:
        """Data Cleaner: compute fill values from train only, apply to both (no leakage)."""
        X_train = train_payload["X"].copy()
        X_test = test_payload["X"].copy()
        strategy = (instance.properties.get("strategy") or "auto").lower()
        fill_value = instance.properties.get("fill_value", "")

        if strategy == "drop_rows":
            X_train = X_train.dropna()
            X_test = X_test.dropna()
        else:
            numeric_cols = X_train.select_dtypes(include=[np.number]).columns
            non_numeric_cols = [col for col in X_train.columns if col not in numeric_cols]
            fill_values = {}

            if strategy in ("auto", "mean"):
                if len(numeric_cols):
                    fill_values.update(X_train[numeric_cols].mean().to_dict())
                if strategy == "auto":
                    for col in non_numeric_cols:
                        if X_train[col].isna().any():
                            mode = X_train[col].mode(dropna=True)
                            fill_values[col] = mode.iloc[0] if not mode.empty else ""
            elif strategy == "median":
                if len(numeric_cols):
                    fill_values.update(X_train[numeric_cols].median().to_dict())
            elif strategy == "mode":
                for col in X_train.columns:
                    mode = X_train[col].mode(dropna=True)
                    fill_values[col] = mode.iloc[0] if not mode.empty else ""
            elif strategy == "constant":
                fill_values = {col: fill_value for col in X_train.columns}
            else:
                raise ValueError(f"Unknown cleaning strategy: {strategy}")

            if fill_values:
                X_train = X_train.fillna(fill_values)
                X_test = X_test.fillna(fill_values)

        base_train = {k: v for k, v in train_payload.items() if k != "X"}
        base_test = {k: v for k, v in test_payload.items() if k != "X"}
        return NodeExecutionResult(
            outputs={
                "train": {"X": X_train, **base_train},
                "test": {"X": X_test, **base_test},
            }
        )

    def _exec_console(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute console node - universal output display for any connected node type.
        
        Intelligently formats output based on the type of data connected:
        - Model outputs: Training metrics, accuracy, predictions
        - DataFrame payloads: Shape, columns, sample data
        - Preprocessing results: Transformations applied
        - Merged data (list): Each item displayed in order
        - Any other data: String representation
        """
        data_input = inputs.get("input")
        
        if data_input is None:
            console_text = ">>> No input connected"
            return NodeExecutionResult(outputs={"console_output": console_text, "passthrough": None})
        
        lines = []
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        # === MERGED DATA (LIST) ===
        # If data is a list (from merge mode), format each item separately
        if isinstance(data_input, list):
            lines.append(f"[{timestamp}] Merged Data: {len(data_input)} items")
            lines.append("")
            
            for idx, item in enumerate(data_input, 1):
                lines.append(f"{'='*60}")
                lines.append(f">>> Item {idx}/{len(data_input)}")
                lines.append(f"{'='*60}")
                
                # Format this item using the same logic as single items
                item_lines = self._format_console_item(item, timestamp)
                lines.extend(item_lines)
                lines.append("")
            
            console_text = "\n".join(lines)
            return NodeExecutionResult(
                outputs={
                        "console_output": console_text,
                        "passthrough": data_input
                }
            )
        
        # Single item - format it
        lines = self._format_console_item(data_input, timestamp)
        console_text = "\n".join(lines)

        # Store console output and pass through the input
        return NodeExecutionResult(
            outputs={
                "console_output": console_text,
                "passthrough": data_input
            }
        )
    
    def _format_console_item(self, data_input: Any, timestamp: str) -> List[str]:
        """Format a single console item based on its type."""
        lines = []
        
        # Detect data type and format accordingly
        if isinstance(data_input, dict):
            # === PRE-FORMATTED OUTPUT (from Extract node's metadata) ===
            # Check if this dict has pre-formatted console output from Extract node
            if "_console_output" in data_input:
                # Use the pre-formatted output directly
                return data_input["_console_output"].split("\n")

            # === DATA VALIDATOR REPORT ===
            # validation_report from Data Validator: full summary without truncation
            if self._is_data_validator_report(data_input):
                return self._format_data_validator_report(data_input, timestamp)

            # === MODEL OUTPUT ===
            # Check for estimator OR algorithm/problem_type which implies a model results dict
            has_estimator = "estimator" in data_input
            has_algo_and_type = "algorithm" in data_input and "problem_type" in data_input

            if has_estimator or has_algo_and_type:
                algorithm = data_input.get("algorithm", "Unknown Model")
                problem_type = data_input.get("problem_type", "unknown")
                dataset_name = data_input.get("dataset_name", "Unknown")
                
                lines.append(f"[{timestamp}] Model: {algorithm}")
                lines.append(f"         Type: {problem_type}")
                lines.append(f"         Dataset: {dataset_name}")
                
                y_true = data_input.get("y_true")
                # Check for both "y_pred" and "predictions" (different nodes use different names)
                # Note: Can't use 'or' with numpy arrays - check None explicitly
                y_pred = data_input.get("y_pred")
                if y_pred is None:
                    y_pred = data_input.get("predictions")
                
                if y_true is not None and y_pred is not None:
                    lines.append("")
                    
                    if problem_type == "classification":
                        try:
                            acc = accuracy_score(y_true, y_pred)
                            lines.append(f">>> accuracy    = {acc:.4f}")
                            
                            report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                            if "weighted avg" in report:
                                lines.append(f">>> precision   = {report['weighted avg']['precision']:.4f}")
                                lines.append(f">>> recall      = {report['weighted avg']['recall']:.4f}")
                                lines.append(f">>> f1_score    = {report['weighted avg']['f1-score']:.4f}")
                            
                            cm = confusion_matrix(y_true, y_pred)
                            lines.append("")
                            lines.append(">>> confusion_matrix:")
                            for row in cm:
                                lines.append("    [" + ", ".join(f"{v:4d}" for v in row) + "]")
                        except Exception as e:
                            lines.append(f">>> error: {e}")
                    
                    elif problem_type == "regression":
                        try:
                            mse = mean_squared_error(y_true, y_pred)
                            rmse = np.sqrt(mse)
                            mae = mean_absolute_error(y_true, y_pred)
                            r2 = r2_score(y_true, y_pred)
                            
                            lines.append(f">>> r2_score = {r2:.4f}")
                            lines.append(f">>> mse      = {mse:.4f}")
                            lines.append(f">>> rmse     = {rmse:.4f}")
                            lines.append(f">>> mae      = {mae:.4f}")
                        except Exception as e:
                            lines.append(f">>> error: {e}")
                
                # Clustering Support (doesn't need y_true)
                if problem_type == "clustering" and y_pred is not None:
                    lines.append("")
                    try:
                        # Display cluster info
                        unique_clusters = np.unique(y_pred)
                        n_clusters = len(unique_clusters)
                        lines.append(f">>> n_clusters = {n_clusters}")
                        
                        # Cluster counts
                        unique, counts = np.unique(y_pred, return_counts=True)
                        lines.append(">>> cluster_counts:")
                        for label, count in zip(unique, counts):
                            lines.append(f"    Cluster {label}: {count} samples")
                            
                        # Silhouette score if available
                        X_test = data_input.get("X_test")
                        if X_test is not None:
                            try:
                                score = silhouette_score(X_test, y_pred)
                                lines.append(f">>> silhouette_score = {score:.4f}")
                            except Exception:
                                pass
                                
                    except Exception as e:
                        lines.append(f">>> error: {e}")
                
                # Feature importance
                estimator = data_input.get("estimator")
                if estimator and hasattr(estimator, "feature_importances_"):
                    try:
                        importances = estimator.feature_importances_
                        encoded_columns = data_input.get("encoded_columns", [])
                        # Use len() check to avoid numpy array boolean ambiguity
                        if len(encoded_columns) > 0 and len(encoded_columns) == len(importances):
                            lines.append("")
                            lines.append(">>> feature_importances (top 5):")
                            sorted_idx = np.argsort(importances)[::-1][:5]
                            for idx in sorted_idx:
                                lines.append(f"    {encoded_columns[idx]}: {importances[idx]:.4f}")
                    except Exception:
                        pass
                
                # Best hyperparameters (for hyperparameter tuning workflows)
                best_params = data_input.get("best_params")
                if isinstance(best_params, dict) and best_params:
                    lines.append("")
                    lines.append(">>> best_params:")
                    for key, value in best_params.items():
                        try:
                            val_str = str(value)
                        except Exception:
                            val_str = repr(value)
                        if len(val_str) > 80:
                            val_str = val_str[:77] + "..."
                        lines.append(f"    {key}: {val_str}")
            
            # === DATAFRAME PAYLOAD ===
            elif "data" in data_input and isinstance(data_input.get("data"), pd.DataFrame):
                df = data_input["data"]
                dataset_name = data_input.get("dataset_name", "DataFrame")
                target = data_input.get("target")
                
                lines.append(f"[{timestamp}] DataFrame: {dataset_name}")
                lines.append(f">>> df.shape = ({df.shape[0]}, {df.shape[1]})")
                
                if target:
                    lines.append(f">>> target = '{target}'")
                
                memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
                lines.append(f">>> memory = {memory_mb:.2f} MB")
                
                # Column types
                lines.append("")
                lines.append(">>> df.dtypes.value_counts():")
                dtype_counts = df.dtypes.value_counts()
                for dtype, count in dtype_counts.items():
                    lines.append(f"    {dtype}: {count}")
                
                # Missing values
                missing = df.isnull().sum()
                total_missing = missing.sum()
                if total_missing > 0:
                    lines.append("")
                    lines.append(f">>> df.isnull().sum(): {total_missing} total")
                    cols_with_missing = missing[missing > 0].head(3)
                    for col, count in cols_with_missing.items():
                        lines.append(f"    {col}: {count}")
                
                # Preprocessors
                preprocessors = data_input.get("preprocessors", [])
                # Guard against numpy arrays or other non-sequence types to avoid
                # "truth value of an array is ambiguous" errors.
                if isinstance(preprocessors, (list, tuple)) and len(preprocessors) > 0:
                    lines.append("")
                    lines.append(f">>> preprocessors: {len(preprocessors)} applied")
                    for p in preprocessors[:3]:
                        if isinstance(p, dict):
                            lines.append(f"    - {p.get('type', 'unknown')}")
                        else:
                            lines.append(f"    - {type(p).__name__}")
                
                # Sample
                lines.append("")
                lines.append(">>> df.head():")
                sample_str = df.head(3).to_string(max_cols=5)
                for line in sample_str.split("\n"):
                    lines.append(f"    {line}")
            
            # === PROFILER FINDINGS ===
            elif "findings" in data_input or "issue_count" in data_input:
                findings = data_input.get("findings", [])
                lines.append(f"[{timestamp}] Profiler: {len(findings)} findings")
                
                if findings:
                    for i, finding in enumerate(findings[:5]):
                        if isinstance(finding, dict):
                            lines.append(f">>> [{i+1}] {finding.get('issue_type', 'Issue')}: {finding.get('column', 'dataset')}")
                        else:
                            lines.append(f">>> [{i+1}] {finding}")
                    if len(findings) > 5:
                        lines.append(f"    ... and {len(findings) - 5} more")
                else:
                    lines.append(">>> No issues found")
            
            # === GENERIC DICT ===
            else:
                # Get all public keys (not starting with underscore)
                public_items = [(k, v) for k, v in data_input.items() if not str(k).startswith("_")]
                
                # Check if this looks like a hyperparameter dict (simple key-value pairs)
                is_simple_dict = len(public_items) > 0 and all(
                    isinstance(k, str) and 
                    (v is None or isinstance(v, (int, float, str, bool)) or 
                     (isinstance(v, (list, tuple)) and len(v) < 10))
                    for k, v in public_items
                )
                
                if is_simple_dict:
                    # Format as hyperparameters/config
                    lines.append(f"[{timestamp}] Parameters")
                    lines.append("")
                    for key, value in public_items:
                        lines.append(f">>> {key} = {value}")
                elif public_items:
                    # General dict with complex values
                    lines.append(f"[{timestamp}] Dictionary ({len(public_items)} items)")
                    lines.append("")
                    for key, value in public_items[:20]:
                        val_str = str(value)
                        val_type = type(value).__name__
                        if len(val_str) > 60:
                            val_str = val_str[:57] + "..."
                        lines.append(f">>> {key} ({val_type}) = {val_str}")
                    if len(public_items) > 20:
                        lines.append(f"    ... and {len(public_items) - 20} more items")
                else:
                    # Empty dict or all private keys - show raw dict info
                    lines.append(f"[{timestamp}] Dictionary (empty or internal)")
                    all_keys = list(data_input.keys())[:10]
                    if all_keys:
                        lines.append(f">>> All keys: {all_keys}")
                    lines.append(f">>> Dict length: {len(data_input)}")
        
        # === PANDAS DATAFRAME DIRECTLY ===
        elif isinstance(data_input, pd.DataFrame):
            df = data_input
            lines.append(f"[{timestamp}] DataFrame")
            lines.append(f">>> df.shape = ({df.shape[0]}, {df.shape[1]})")
            lines.append("")
            lines.append(">>> df.head():")
            sample_str = df.head(3).to_string(max_cols=5)
            for line in sample_str.split("\n"):
                lines.append(f"    {line}")
        
        # === STRING OR OTHER ===
        else:
            lines.append(f"[{timestamp}] Output:")
            lines.append(f">>> {str(data_input)}")
        
        return lines

    def _is_data_validator_report(self, d: Dict[str, Any]) -> bool:
        """True if dict looks like Data Validator validation_report output."""
        if not d or not isinstance(d, dict):
            return False
        keys = set(d.keys())
        validator_keys = {"missing_values", "duplicates", "outliers", "data_types", "ranges"}
        return bool(keys & validator_keys)

    def _format_data_validator_report(self, report: Dict[str, Any], timestamp: str) -> List[str]:
        """Format Data Validator report as a full, readable console summary (no truncation)."""
        lines = []
        lines.append(f"[{timestamp}] Data Validator — Summary")
        lines.append("=" * 60)

        # Missing values
        mv = report.get("missing_values")
        if mv is not None:
            lines.append("")
            lines.append(">>> Missing values")
            counts = mv.get("counts") if isinstance(mv, dict) else None
            percentages = mv.get("percentages") if isinstance(mv, dict) else None
            if isinstance(counts, dict) and counts:
                for col in sorted(counts.keys()):
                    cnt = counts[col]
                    if isinstance(percentages, dict) and col in percentages:
                        pct = percentages[col]
                        lines.append(f"    {col}: {cnt} ({pct:.2f}%)")
                    else:
                        lines.append(f"    {col}: {cnt}")
            else:
                lines.append("    None")
        elif "missing_values" in report:
            lines.append("")
            lines.append(">>> Missing values: (no missing)")

        # Duplicates
        dup = report.get("duplicates")
        if dup is not None and isinstance(dup, dict):
            lines.append("")
            lines.append(">>> Duplicates")
            c = dup.get("count", 0)
            p = dup.get("percentage", 0)
            lines.append(f"    Duplicate rows: {c} ({p:.2f}%)")

        # Outliers (IQR-based)
        out = report.get("outliers")
        if out is not None and isinstance(out, dict) and out:
            lines.append("")
            lines.append(">>> Outliers (IQR method)")
            for col in sorted(out.keys()):
                v = out[col]
                if isinstance(v, dict):
                    cnt = v.get("count", 0)
                    pct = v.get("percentage", 0)
                    lines.append(f"    {col}: {cnt} ({pct:.2f}%)")
                else:
                    lines.append(f"    {col}: {v}")
        elif out is not None and isinstance(out, dict):
            lines.append("")
            lines.append(">>> Outliers: (none)")

        # Data types (show all; if very many columns, cap display)
        dt = report.get("data_types")
        if dt is not None and isinstance(dt, dict):
            lines.append("")
            lines.append(">>> Data types")
            max_cols = 50
            items = sorted(dt.items())
            for col, dtype in items[:max_cols]:
                lines.append(f"    {col}: {dtype}")
            if len(items) > max_cols:
                lines.append(f"    ... and {len(items) - max_cols} more columns")

        # Ranges (min, max, mean, std per numeric column)
        rng = report.get("ranges")
        if rng is not None and isinstance(rng, dict):
            lines.append("")
            lines.append(">>> Numeric ranges (min, max, mean, std)")
            max_cols = 50
            items = sorted(rng.items())
            for col, stats in items[:max_cols]:
                if isinstance(stats, dict):
                    mn = stats.get("min", "")
                    mx = stats.get("max", "")
                    mu = stats.get("mean", "")
                    sd = stats.get("std", "")
                    mu_f = f"{mu:.4f}" if isinstance(mu, (int, float)) and not (isinstance(mu, float) and np.isnan(mu)) else str(mu)
                    sd_f = f"{sd:.4f}" if isinstance(sd, (int, float)) and not (isinstance(sd, float) and np.isnan(sd)) else str(sd)
                    lines.append(f"    {col}: min={mn}, max={mx}, mean={mu_f}, std={sd_f}")
                else:
                    lines.append(f"    {col}: {stats}")
            if len(items) > max_cols:
                lines.append(f"    ... and {len(items) - max_cols} more columns")

        return lines
    
    def _exec_data_profiler(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute data profiler node - analyzes dataset without modifying it."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Data Profiler requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        
        # Initialize profiler with target column if available
        from pathlib import Path
        config_dir = Path.home() / ".aurora_ml"
        rules_path = config_dir / "profiler_rules.json"
        
        target_column = payload.get("target")
        profiler = DataProfiler(
            rules_path=rules_path if rules_path.exists() else None,
            target_column=target_column
        )
        
        # Run profiling
        findings = profiler.profile(df)
        
        # Create comprehensive console output using default console format
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        console_lines = []
        console_lines.append(f"[{timestamp}] Data Profiler")
        console_lines.append(f">>> df.shape = ({df.shape[0]}, {df.shape[1]})")
        console_lines.append(f">>> total_findings = {len(findings.findings)}")
        console_lines.append("")
        
        # Group findings by type
        leakage_findings = [f for f in findings.findings if f.issue_type == "DATA_LEAKAGE"]
        other_findings = [f for f in findings.findings if f.issue_type != "DATA_LEAKAGE"]
        
        # Data Leakage Section
        if leakage_findings:
            console_lines.append(f">>> data_leakage_detected = {len(leakage_findings)}")
            console_lines.append("")
            console_lines.append(">>> leakage_columns:")
            
            for finding in leakage_findings:
                details = finding.details
                leakage_type = details.get('leakage_type', 'Unknown')
                
                # Format column name
                console_lines.append(f"    {finding.column}:")
                
                # Show relevant metrics based on leakage type
                if leakage_type == "PERFECT_CORRELATION":
                    match_ratio = details.get('match_ratio')
                    if match_ratio is not None:
                        console_lines.append(f"        type = 'PERFECT_CORRELATION'")
                        console_lines.append(f"        match_ratio = {match_ratio:.4f}")
                elif leakage_type == "HIGH_CORRELATION":
                    correlation = details.get('correlation')
                    if correlation is not None:
                        console_lines.append(f"        type = 'HIGH_CORRELATION'")
                        console_lines.append(f"        correlation = {correlation:.4f}")
                elif leakage_type == "HIGH_MUTUAL_INFORMATION":
                    mi_score = details.get('mutual_information')
                    if mi_score is not None:
                        console_lines.append(f"        type = 'HIGH_MUTUAL_INFORMATION'")
                        console_lines.append(f"        mutual_information = {mi_score:.4f}")
                elif leakage_type == "PERFECT_SEPARATION":
                    separation_ratio = details.get('separation_ratio')
                    if separation_ratio is not None:
                        console_lines.append(f"        type = 'PERFECT_SEPARATION'")
                        console_lines.append(f"        separation_ratio = {separation_ratio:.4f}")
                elif leakage_type == "SUSPICIOUS_NAME":
                    pattern = details.get('matched_pattern')
                    if pattern:
                        console_lines.append(f"        type = 'SUSPICIOUS_NAME'")
                        console_lines.append(f"        matched_pattern = '{pattern}'")
                elif leakage_type == "POTENTIAL_AGGREGATION":
                    unique_ratio = details.get('unique_ratio')
                    if unique_ratio is not None:
                        console_lines.append(f"        type = 'POTENTIAL_AGGREGATION'")
                        console_lines.append(f"        unique_ratio = {unique_ratio:.4f}")
            
            console_lines.append("")
        
        # Other Findings Summary
        if other_findings:
            # Group by issue type
            findings_by_type = {}
            for finding in other_findings:
                issue_type = finding.issue_type
                if issue_type not in findings_by_type:
                    findings_by_type[issue_type] = []
                findings_by_type[issue_type].append(finding)
            
            console_lines.append(f">>> other_findings = {len(other_findings)}")
            console_lines.append("")
            console_lines.append(">>> findings_by_type:")
            for issue_type, type_findings in findings_by_type.items():
                console_lines.append(f"    {issue_type} = {len(type_findings)}")
        
        console_message = "\n".join(console_lines)
        
        # Return findings and pass through original dataframe unchanged
        outputs = {
            "findings": findings.to_dict(),
            "dataframe": {
                "data": df,  # Original dataframe, unchanged
                "target": payload.get("target"),
                "problem_type": payload.get("problem_type"),
                "dataset_id": payload.get("dataset_id"),
                "dataset_name": payload.get("dataset_name"),
                "raw_schema": payload.get("raw_schema"),
                "preprocessors": payload.get("preprocessors", []),
            },
            "console_output": console_message  # Add console output for embedded console
        }
        if console_message:
            outputs["console_notification"] = console_message
        
        return NodeExecutionResult(outputs=outputs)

    def _infer_column_types(
        self,
        df: pd.DataFrame,
        target_col: Optional[str],
        insights_dict: Optional[Dict[str, Any]]
    ) -> Dict[str, str]:
        """Infer column types for Feature Router.
        
        Args:
            df: The dataframe to analyze
            target_col: Optional target column name to exclude from feature groups
            insights_dict: Optional profiler findings dict with 'findings' list
            
        Returns:
            Dict mapping column name to type: 'numerical', 'categorical', 'boolean', 'datetime', 'id_like'
        """
        column_types: Dict[str, str] = {}
        
        # First, extract ID-like columns from profiler findings if available
        id_like_columns: set = set()
        if insights_dict and "findings" in insights_dict:
            for finding in insights_dict["findings"]:
                if isinstance(finding, dict) and finding.get("issue_type") == "ID_LIKE_COLUMN":
                    col_name = finding.get("column")
                    if col_name:
                        id_like_columns.add(col_name)
        
        # Analyze each column
        for col in df.columns:
            # Skip target column
            if target_col and col == target_col:
                continue
            
            # Check if ID-like from profiler findings (highest priority)
            if col in id_like_columns:
                column_types[col] = "id_like"
                continue
            
            dtype = df[col].dtype
            
            # Boolean check
            if pd.api.types.is_bool_dtype(dtype):
                column_types[col] = "boolean"
                continue
            
            # Datetime check
            if pd.api.types.is_datetime64_any_dtype(dtype):
                column_types[col] = "datetime"
                continue
            
            # Numeric check
            if pd.api.types.is_numeric_dtype(dtype):
                # Check if it's actually a boolean encoded as int (only 0 and 1)
                unique_vals = df[col].dropna().unique()
                if len(unique_vals) <= 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                    column_types[col] = "boolean"
                else:
                    column_types[col] = "numerical"
                continue
            
            # Categorical / object check
            if pd.api.types.is_categorical_dtype(dtype) or dtype == object:
                # Check cardinality for potential ID-like detection (if not already caught by profiler)
                n_unique = df[col].nunique()
                n_total = len(df[col].dropna())
                if n_total > 50 and n_unique / n_total > 0.95:
                    # Very high cardinality, likely ID-like
                    column_types[col] = "id_like"
                else:
                    column_types[col] = "categorical"
                continue
            
            # Default to categorical for unknown types
            column_types[col] = "categorical"
        
        return column_types

    def _exec_feature_router(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Feature Router node - routes dataframe columns by type.
        
        Routes the dataframe into typed groups (numerical, categorical, boolean, datetime, id_like)
        using dataframe dtypes plus optional profiler findings. No data mutation.
        """
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Feature Router requires dataframe input")
        
        df: pd.DataFrame = payload["data"]
        target_col = payload.get("target")
        
        # Get optional profiler insights
        insights = inputs.get("insights")
        
        # Infer column types
        column_types = self._infer_column_types(df, target_col, insights)
        
        # Group columns by type
        groups: Dict[str, list] = {
            "numerical": [],
            "categorical": [],
            "boolean": [],
            "datetime": [],
            "id_like": [],
        }
        
        for col, col_type in column_types.items():
            if col_type in groups:
                groups[col_type].append(col)
        
        # Store feature groups in node properties for dynamic port generation
        import json
        instance.properties["_feature_groups"] = json.dumps(groups)
        
        # Build outputs - only for non-empty groups (dynamic ports)
        outputs: Dict[str, Any] = {}
        schema_version = 1
        
        for group_name, columns in groups.items():
            if columns:  # Only emit for non-empty groups
                group_df = df[columns].copy()
                outputs[group_name] = {
                    "data": group_df,
                    "columns": columns,
                    "feature_type": group_name,
                    "schema_version": schema_version,
                    # Preserve metadata from original payload
                    "target": target_col,
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                }
        
        return NodeExecutionResult(outputs=outputs)

    def _exec_outlier_treatment(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Outlier Treatment node - handles extreme values in numerical features.
        Leakage-free when train and test are connected: thresholds computed from train only, applied to both.
        """
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        payload = inputs.get("dataframe")
        if train_payload is not None and test_payload is not None:
            return self._exec_outlier_treatment_train_test(train_payload, test_payload, instance)
        if payload is not None:
            logging.getLogger(__name__).warning(
                "Outlier Treatment received a single dataframe. Thresholds (IQR/percentiles/mean/std) are learned from it. "
                "For leakage-free pipelines: connect Train/Test Split outputs to this node's train and test inputs."
            )
            return self._exec_outlier_treatment_single(payload, instance)
        raise ValueError("Outlier Treatment requires either a single dataframe or both train and test inputs.")
    
    def _exec_outlier_treatment_single(self, payload: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Outlier treatment on a single dataframe (fit and apply on same data)."""
        df: pd.DataFrame = payload["data"].copy()
        strategy = (instance.properties.get("strategy") or "iqr").lower()
        columns_str = instance.properties.get("columns", "").strip()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            numeric_cols = [col for col in numeric_cols if col in specified_cols]
        if not numeric_cols:
            return NodeExecutionResult(outputs={"dataframe": payload})
        df_processed = self._apply_outlier_bounds(df.copy(), df, numeric_cols, strategy, instance)
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_processed,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )
    
    def _compute_outlier_bounds(
        self, df: pd.DataFrame, numeric_cols: list, strategy: str, instance: NodeInstance
    ) -> Dict[str, tuple]:
        """Compute lower/upper bounds from dataframe (train only) for each column."""
        bounds = {}
        for col in numeric_cols:
            if col not in df.columns:
                continue
            values = df[col].dropna()
            if len(values) < 3:
                continue
            if strategy == "percentile":
                lower_pct = float(instance.properties.get("lower_percentile", "1.0"))
                upper_pct = float(instance.properties.get("upper_percentile", "99.0"))
                bounds[col] = (np.percentile(values, lower_pct), np.percentile(values, upper_pct))
            elif strategy == "iqr":
                Q1 = values.quantile(0.25)
                Q3 = values.quantile(0.75)
                IQR = Q3 - Q1
                multiplier = float(instance.properties.get("iqr_multiplier", "1.5"))
                bounds[col] = (Q1 - multiplier * IQR, Q3 + multiplier * IQR)
            elif strategy == "zscore":
                threshold = float(instance.properties.get("zscore_threshold", "3.0"))
                mean_val = values.mean()
                std_val = values.std()
                if std_val > 0:
                    bounds[col] = (mean_val - threshold * std_val, mean_val + threshold * std_val)
            elif strategy == "winsorize":
                if not SCIPY_AVAILABLE or mstats is None:
                    continue
                limits = float(instance.properties.get("winsorize_limit", "0.05"))
                w = mstats.winsorize(values, limits=[limits, limits])
                bounds[col] = (float(np.min(w)), float(np.max(w)))
        return bounds
    
    def _apply_outlier_bounds(
        self,
        df_processed: pd.DataFrame,
        df_fit: pd.DataFrame,
        numeric_cols: list,
        strategy: str,
        instance: NodeInstance,
    ) -> pd.DataFrame:
        """Apply outlier bounds: clip (percentile/iqr/zscore) or winsorize using bounds from df_fit."""
        bounds = self._compute_outlier_bounds(df_fit, numeric_cols, strategy, instance)
        for col, (lo, hi) in bounds.items():
            if col not in df_processed.columns:
                continue
            if strategy == "winsorize":
                df_processed[col] = df_processed[col].clip(lower=lo, upper=hi)
            else:
                df_processed[col] = df_processed[col].clip(lower=lo, upper=hi)
        return df_processed
    
    def _exec_outlier_treatment_train_test(
        self, train_payload: Dict[str, Any], test_payload: Dict[str, Any], instance: NodeInstance
    ) -> NodeExecutionResult:
        """Outlier treatment: compute thresholds from train only, apply to both (no leakage)."""
        strategy = (instance.properties.get("strategy") or "iqr").lower()
        columns_str = instance.properties.get("columns", "").strip()
        X_train = train_payload["X"]
        X_test = test_payload["X"]
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        if columns_str:
            specified = [c.strip() for c in columns_str.split(",") if c.strip()]
            numeric_cols = [c for c in numeric_cols if c in specified]
        if not numeric_cols:
            return NodeExecutionResult(outputs={"train": train_payload, "test": test_payload})
        X_train_out = self._apply_outlier_bounds(X_train.copy(), X_train, numeric_cols, strategy, instance)
        X_test_out = self._apply_outlier_bounds(X_test.copy(), X_train, numeric_cols, strategy, instance)
        return NodeExecutionResult(
            outputs={
                "train": {
                    **train_payload,
                    "X": X_train_out,
                },
                "test": {
                    **test_payload,
                    "X": X_test_out,
                },
            }
        )

    def _exec_distribution_transform(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Distribution Transformation node - corrects skewed numerical feature distributions.
        Leakage-free when train and test are connected: fit on train only, transform both.
        """
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        payload = inputs.get("dataframe")
        if train_payload is not None and test_payload is not None:
            return self._exec_distribution_transform_train_test(train_payload, test_payload, instance)
        if payload is not None:
            logging.getLogger(__name__).warning(
                "Distribution Transformation received a single dataframe. Parameters are learned from it. "
                "For leakage-free pipelines: connect Train/Test Split outputs to this node's train and test inputs."
            )
            return self._exec_distribution_transform_single(payload, instance)
        raise ValueError("Distribution Transformation requires either a single dataframe or both train and test inputs.")
    
    def _exec_distribution_transform_single(self, payload: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Distribution transform on a single dataframe."""
        df: pd.DataFrame = payload["data"].copy()
        transform_type = (instance.properties.get("transform_type") or "log").lower()
        columns_str = instance.properties.get("columns", "").strip()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            numeric_cols = [col for col in numeric_cols if col in specified_cols]
        if not numeric_cols:
            return NodeExecutionResult(outputs={"dataframe": payload})
        df_processed = df.copy()
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 3:
                continue
            
            # Skip if all values are non-positive and transform requires positive values
            if transform_type in ("log", "boxcox") and (values <= 0).any():
                continue  # Skip unsafe transformations
            
            try:
                if transform_type == "log":
                    # Natural logarithm
                    df_processed[col] = np.log1p(df_processed[col] - df_processed[col].min() + 1)
                
                elif transform_type == "sqrt":
                    # Square root (shift to ensure non-negative)
                    min_val = df_processed[col].min()
                    if min_val < 0:
                        df_processed[col] = np.sqrt(df_processed[col] - min_val)
                    else:
                        df_processed[col] = np.sqrt(df_processed[col])
                
                elif transform_type == "boxcox":
                    # Box-Cox transformation (requires positive values)
                    if not SCIPY_AVAILABLE or boxcox is None:
                        raise ValueError("Box-Cox transformation requires scipy. Install with: pip install scipy")
                    positive_values = df_processed[col] - df_processed[col].min() + 1
                    transformed, _ = boxcox(positive_values)
                    df_processed[col] = transformed
                
                elif transform_type == "yeojohnson":
                    # Yeo-Johnson transformation (handles negative values)
                    from sklearn.preprocessing import PowerTransformer
                    transformer = PowerTransformer(method='yeo-johnson', standardize=False)
                    col_data = df_processed[[col]].values
                    df_processed[col] = transformer.fit_transform(col_data).flatten()
                
            except Exception:
                # If transformation fails, skip this column
                continue
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_processed,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )
    
    def _exec_distribution_transform_train_test(
        self, train_payload: Dict[str, Any], test_payload: Dict[str, Any], instance: NodeInstance
    ) -> NodeExecutionResult:
        """Distribution transform: fit on train only, transform both (no leakage)."""
        transform_type = (instance.properties.get("transform_type") or "log").lower()
        columns_str = instance.properties.get("columns", "").strip()
        X_train = train_payload["X"]
        X_test = test_payload["X"]
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        if columns_str:
            specified = [c.strip() for c in columns_str.split(",") if c.strip()]
            numeric_cols = [c for c in numeric_cols if c in specified]
        if not numeric_cols:
            return NodeExecutionResult(outputs={"train": train_payload, "test": test_payload})
        X_train_out = X_train.copy()
        X_test_out = X_test.copy()
        for col in numeric_cols:
            if col not in X_train.columns:
                continue
            train_vals = X_train[col].dropna()
            if len(train_vals) < 3:
                continue
            if transform_type in ("log", "boxcox") and (train_vals <= 0).any():
                continue
            try:
                if transform_type == "log":
                    shift = float(X_train[col].min()) - 1
                    X_train_out[col] = np.log1p(X_train[col] - shift)
                    X_test_out[col] = np.log1p(X_test[col] - shift)
                elif transform_type == "sqrt":
                    min_val = float(X_train[col].min())
                    X_train_out[col] = np.sqrt(X_train[col] - min_val) if min_val < 0 else np.sqrt(X_train[col])
                    X_test_out[col] = np.sqrt(X_test[col] - min_val) if min_val < 0 else np.sqrt(X_test[col])
                elif transform_type == "boxcox":
                    if not SCIPY_AVAILABLE or boxcox is None:
                        continue
                    pos_train = X_train[col] - X_train[col].min() + 1
                    _, lam = boxcox(pos_train)
                    X_train_out[col] = boxcox(X_train[col] - X_train[col].min() + 1, lmbda=lam)
                    X_test_out[col] = boxcox(X_test[col] - X_train[col].min() + 1, lmbda=lam)
                elif transform_type == "yeojohnson":
                    from sklearn.preprocessing import PowerTransformer
                    pt = PowerTransformer(method='yeo-johnson', standardize=False)
                    X_train_out[col] = pt.fit_transform(X_train[[col]]).flatten()
                    X_test_out[col] = pt.transform(X_test[[col]]).flatten()
            except Exception:
                continue
        return NodeExecutionResult(
            outputs={
                "train": {**train_payload, "X": X_train_out},
                "test": {**test_payload, "X": X_test_out},
            }
        )

    def _exec_categorical_normalize(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Categorical Value Normalization node - cleans inconsistent categorical values."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Categorical Value Normalization requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        columns_str = instance.properties.get("columns", "").strip()
        case_handling = (instance.properties.get("case_handling") or "lower").lower()
        strip_whitespace = instance.properties.get("strip_whitespace", "true").lower() == "true"
        
        # Get categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in categorical_cols:
            categorical_cols.remove(target_col)  # Exclude target column
        
        # If specific columns specified, filter to those
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            categorical_cols = [col for col in categorical_cols if col in specified_cols]
        
        if not categorical_cols:
            return NodeExecutionResult(outputs={"dataframe": payload})
        
        df_processed = df.copy()
        
        for col in categorical_cols:
            if df_processed[col].dtype.name == 'category':
                df_processed[col] = df_processed[col].astype(str)
            
            # Strip whitespace
            if strip_whitespace:
                df_processed[col] = df_processed[col].astype(str).str.strip()
            
            # Case normalization
            if case_handling == "lower":
                df_processed[col] = df_processed[col].str.lower()
            elif case_handling == "upper":
                df_processed[col] = df_processed[col].str.upper()
            elif case_handling == "title":
                df_processed[col] = df_processed[col].str.title()
            # "preserve" means no case change
            
            # Replace empty strings with NaN, then back to string to maintain consistency
            df_processed[col] = df_processed[col].replace('', np.nan)
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_processed,
                    "target": payload["target"],
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_rare_category_consolidation(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Rare Category Consolidation. Leakage-free when train and test are connected: thresholds from train only."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is not None and test_payload is not None:
            return self._exec_rare_category_consolidation_train_test(train_payload, test_payload, instance)

        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Rare Category Consolidation requires dataframe input or train and test inputs")
        
        df: pd.DataFrame = payload["data"].copy()
        columns_str = instance.properties.get("columns", "").strip()
        threshold_type = (instance.properties.get("threshold_type") or "count").lower()
        threshold_value = instance.properties.get("threshold_value", "5")
        fallback_label = instance.properties.get("fallback_label", "Other")
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in categorical_cols:
            categorical_cols.remove(target_col)
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            categorical_cols = [col for col in categorical_cols if col in specified_cols]
        
        if not categorical_cols:
            return NodeExecutionResult(outputs={"dataframe": payload})
        
        df_processed = df.copy()
        for col in categorical_cols:
            value_counts = df_processed[col].value_counts()
            total_count = len(df_processed[col].dropna())
            if threshold_type == "count":
                threshold = int(threshold_value)
                rare_categories = value_counts[value_counts < threshold].index.tolist()
            elif threshold_type == "percentage":
                threshold_pct = float(threshold_value) / 100.0
                threshold = max(1, int(total_count * threshold_pct))
                rare_categories = value_counts[value_counts < threshold].index.tolist()
            else:
                raise ValueError(f"Unknown threshold type: {threshold_type}")
            if rare_categories:
                df_processed[col] = df_processed[col].replace(rare_categories, fallback_label)

        logging.getLogger(__name__).warning(
            "Rare Category Consolidation received a single dataframe. Frequency thresholds are learned from it. "
            "If this data is later split into train/test, that causes data leakage. "
            "For leakage-free pipelines: connect Train/Test Split outputs to this node's train and test inputs."
        )
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_processed,
                    "target": payload["target"],
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_rare_category_consolidation_train_test(
        self, train_payload: Dict[str, Any], test_payload: Dict[str, Any], instance: NodeInstance
    ) -> NodeExecutionResult:
        """Rare Category Consolidation: compute rare categories from train only, apply mapping to both (no leakage)."""
        X_train = train_payload["X"].copy()
        X_test = test_payload["X"].copy()
        columns_str = instance.properties.get("columns", "").strip()
        threshold_type = (instance.properties.get("threshold_type") or "count").lower()
        threshold_value = instance.properties.get("threshold_value", "5")
        fallback_label = instance.properties.get("fallback_label", "Other")

        categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            categorical_cols = [col for col in categorical_cols if col in specified_cols]

        if not categorical_cols:
            return NodeExecutionResult(outputs={"train": train_payload, "test": test_payload})

        replace_map = {}
        for col in categorical_cols:
            value_counts = X_train[col].value_counts()
            total_count = len(X_train[col].dropna())
            if threshold_type == "count":
                threshold = int(threshold_value)
                rare_categories = value_counts[value_counts < threshold].index.tolist()
            elif threshold_type == "percentage":
                threshold_pct = float(threshold_value) / 100.0
                threshold = max(1, int(total_count * threshold_pct))
                rare_categories = value_counts[value_counts < threshold].index.tolist()
            else:
                raise ValueError(f"Unknown threshold type: {threshold_type}")
            if rare_categories:
                replace_map[col] = {c: fallback_label for c in rare_categories}

        for col, mapping in replace_map.items():
            X_train[col] = X_train[col].replace(mapping)
            X_test[col] = X_test[col].replace(mapping)

        base_train = {k: v for k, v in train_payload.items() if k != "X"}
        base_test = {k: v for k, v in test_payload.items() if k != "X"}
        return NodeExecutionResult(
            outputs={
                "train": {"X": X_train, **base_train},
                "test": {"X": X_test, **base_test},
            }
        )

    def _exec_categorical_encoding(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Categorical Feature Encoding node - converts categorical to numerical.
        Leakage-free when train and test are connected: fit on train only (vocabulary/frequency/target means), transform both.
        """
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        payload = inputs.get("dataframe")
        if train_payload is not None and test_payload is not None:
            return self._exec_categorical_encoding_train_test(train_payload, test_payload, instance)
        if payload is not None:
            logging.getLogger(__name__).warning(
                "Categorical Encoding received a single dataframe. Encoders (vocabulary/frequency/target means) are learned from it. "
                "For leakage-free pipelines: connect Train/Test Split outputs to this node's train and test inputs."
            )
            return self._exec_categorical_encoding_single(payload, instance)
        raise ValueError("Categorical Encoding requires either a single dataframe or both train and test inputs.")
    
    def _exec_categorical_encoding_single(self, payload: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Categorical encoding on a single dataframe (fit_transform)."""
        df: pd.DataFrame = payload["data"].copy()
        default_encoding = (instance.properties.get("encoding_method") or "one_hot").lower()
        columns_str = instance.properties.get("columns", "").strip()
        handle_unknown = instance.properties.get("handle_unknown", "error")
        
        # Parse per-column encodings
        column_encodings_str = instance.properties.get("column_encodings", "{}")
        try:
            column_encodings = json.loads(column_encodings_str)
        except json.JSONDecodeError:
            column_encodings = {}
        
        # Get target column (to exclude from encoding)
        target_col = payload.get("target")
        
        # Determine columns to encode
        if columns_str:
            # Parse columns (JSON array or comma-separated)
            if columns_str.startswith("["):
                try:
                    specified_cols = json.loads(columns_str)
                except json.JSONDecodeError:
                    specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            else:
                specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            # Only encode specified columns that exist and are categorical
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            cols_to_encode = [c for c in specified_cols if c in categorical_cols and c != target_col]
        else:
            # If no columns specified, encode all categorical columns except target
            cols_to_encode = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if target_col and target_col in cols_to_encode:
                cols_to_encode.remove(target_col)
        
        if not cols_to_encode:
            return NodeExecutionResult(outputs={"dataframe": payload})
        
        df_processed = df.copy()
        n_hash_features = int(instance.properties.get("hash_features", "10"))
        
        # Group columns by encoding method for efficient processing
        # When user selected specific columns, use per-column encodings only
        # When no columns specified (encoding all categoricals), use default_encoding
        encoding_groups = {}  # method -> [columns]
        use_per_column = bool(columns_str)  # User specified columns = use per-column encodings
        
        for col in cols_to_encode:
            if use_per_column:
                # User specified columns - must use per-column encoding (required)
                method = column_encodings.get(col, "one_hot").lower()  # Fallback to one_hot if somehow missing
            else:
                # No columns specified - use default encoding for all
                method = default_encoding
            
            if method not in encoding_groups:
                encoding_groups[method] = []
            encoding_groups[method].append(col)
        
        # Apply each encoding method to its columns
        for method, cols in encoding_groups.items():
            if method == "one_hot":
                encoder = OneHotEncoder(sparse_output=False, handle_unknown=handle_unknown, drop='first')
                encoded = encoder.fit_transform(df_processed[cols])
                encoded_df = pd.DataFrame(
                    encoded, 
                    columns=encoder.get_feature_names_out(cols),
                    index=df_processed.index
                )
                df_processed = df_processed.drop(columns=cols)
                df_processed = pd.concat([df_processed, encoded_df], axis=1)
            
            elif method == "ordinal":
                encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                df_processed[cols] = encoder.fit_transform(df_processed[cols])
            elif method == "nominal":
                # Nominal = label-style integer codes (unordered categories); same as ordinal
                encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                df_processed[cols] = encoder.fit_transform(df_processed[cols])
            elif method == "binary":
                import math
                for col in cols:
                    s = df_processed[col].astype(str)
                    uniques = s.unique().tolist()
                    mapping = {u: i for i, u in enumerate(uniques)}
                    n = max(len(uniques), 1)
                    n_bits = max(1, math.ceil(math.log2(n)))
                    def code_to_bits(c: int) -> List[int]:
                        c = max(0, int(c))
                        return [(c >> i) & 1 for i in range(n_bits)]
                    rows = [code_to_bits(mapping.get(v, 0)) for v in s]
                    new_col_names = [f"{col}_b{i}" for i in range(n_bits)]
                    df_new = pd.DataFrame(rows, columns=new_col_names, index=df_processed.index)
                    df_processed = df_processed.drop(columns=[col])
                    df_processed = pd.concat([df_processed, df_new], axis=1)
            
            elif method == "frequency":
                for col in cols:
                    freq_map = df_processed[col].value_counts().to_dict()
                    df_processed[col] = df_processed[col].map(freq_map).fillna(0)
            
            elif method == "hashing":
                for col in cols:
                    df_processed[col] = df_processed[col].astype(str).apply(
                        lambda x: hash(x) % n_hash_features
                    )
            
            elif method == "target":
                if not target_col:
                    raise ValueError("Target encoding requires a target column to be set")
                for col in cols:
                    target_means = df_processed.groupby(col)[target_col].mean().to_dict()
                    df_processed[col] = df_processed[col].map(target_means)
                    df_processed[col] = df_processed[col].fillna(df_processed[target_col].mean())
            
            else:
                raise ValueError(f"Unknown encoding method: {method}")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_processed,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )
    
    def _exec_categorical_encoding_train_test(
        self, train_payload: Dict[str, Any], test_payload: Dict[str, Any], instance: NodeInstance
    ) -> NodeExecutionResult:
        """Categorical encoding: fit on train only, transform both (no leakage)."""
        default_encoding = (instance.properties.get("encoding_method") or "one_hot").lower()
        columns_str = instance.properties.get("columns", "").strip()
        handle_unknown = instance.properties.get("handle_unknown", "error")
        column_encodings_str = instance.properties.get("column_encodings", "{}")
        try:
            column_encodings = json.loads(column_encodings_str)
        except json.JSONDecodeError:
            column_encodings = {}
        n_hash_features = int(instance.properties.get("hash_features", "10"))
        
        X_train = train_payload["X"]
        X_test = test_payload["X"]
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        
        cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
        if columns_str:
            specified = [c.strip() for c in columns_str.split(",") if c.strip()]
            cat_cols = [c for c in cat_cols if c in specified]
        use_per_column = bool(columns_str)
        if not cat_cols:
            return NodeExecutionResult(outputs={"train": train_payload, "test": test_payload})
        
        X_train_out = X_train.copy()
        X_test_out = X_test.copy()
        target_col = train_payload.get("target") if isinstance(train_payload.get("target"), str) else None
        if target_col and target_col in cat_cols:
            cat_cols = [c for c in cat_cols if c != target_col]
        y_train = train_payload.get("y")
        
        encoding_groups = {}
        for col in cat_cols:
            method = column_encodings.get(col, default_encoding).lower() if use_per_column else default_encoding
            encoding_groups.setdefault(method, []).append(col)
        
        for method, cols in encoding_groups.items():
            if method == "one_hot":
                encoder = OneHotEncoder(sparse_output=False, handle_unknown=handle_unknown, drop='first')
                enc_train = encoder.fit_transform(X_train_out[cols])
                enc_test = encoder.transform(X_test_out[cols])
                train_df = pd.DataFrame(enc_train, columns=encoder.get_feature_names_out(cols), index=X_train_out.index)
                test_df = pd.DataFrame(enc_test, columns=encoder.get_feature_names_out(cols), index=X_test_out.index)
                X_train_out = X_train_out.drop(columns=cols)
                X_test_out = X_test_out.drop(columns=cols)
                X_train_out = pd.concat([X_train_out, train_df], axis=1)
                X_test_out = pd.concat([X_test_out, test_df], axis=1)
            elif method == "ordinal":
                encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                X_train_out[cols] = encoder.fit_transform(X_train_out[cols])
                X_test_out[cols] = encoder.transform(X_test_out[cols])
            elif method == "nominal":
                encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                X_train_out[cols] = encoder.fit_transform(X_train_out[cols])
                X_test_out[cols] = encoder.transform(X_test_out[cols])
            elif method == "binary":
                import math
                for col in cols:
                    s_train = X_train_out[col].astype(str)
                    s_test = X_test_out[col].astype(str)
                    uniques = s_train.unique().tolist()
                    mapping = {u: i for i, u in enumerate(uniques)}
                    n = max(len(uniques), 1)
                    n_bits = max(1, math.ceil(math.log2(n)))
                    train_rows = [[(mapping.get(v, 0) >> i) & 1 for i in range(n_bits)] for v in s_train]
                    test_rows = [[(mapping.get(v, 0) >> i) & 1 for i in range(n_bits)] for v in s_test]
                    new_col_names = [f"{col}_b{i}" for i in range(n_bits)]
                    train_df = pd.DataFrame(train_rows, columns=new_col_names, index=X_train_out.index)
                    test_df = pd.DataFrame(test_rows, columns=new_col_names, index=X_test_out.index)
                    X_train_out = X_train_out.drop(columns=[col])
                    X_test_out = X_test_out.drop(columns=[col])
                    X_train_out = pd.concat([X_train_out, train_df], axis=1)
                    X_test_out = pd.concat([X_test_out, test_df], axis=1)
            elif method == "frequency":
                for col in cols:
                    freq_map = X_train_out[col].value_counts().to_dict()
                    X_train_out[col] = X_train_out[col].map(freq_map).fillna(0)
                    X_test_out[col] = X_test_out[col].map(freq_map).fillna(0)
            elif method == "hashing":
                for col in cols:
                    X_train_out[col] = X_train_out[col].astype(str).apply(lambda x: hash(x) % n_hash_features)
                    X_test_out[col] = X_test_out[col].astype(str).apply(lambda x: hash(x) % n_hash_features)
            elif method == "target":
                if not target_col or y_train is None:
                    raise ValueError("Target encoding requires target column and labels in train payload.")
                global_mean = float(pd.Series(y_train).mean())
                for col in cols:
                    train_means = pd.Series(y_train).groupby(X_train_out[col]).mean()
                    X_train_out[col] = X_train_out[col].map(train_means).fillna(global_mean)
                    X_test_out[col] = X_test_out[col].map(train_means).fillna(global_mean)
            else:
                raise ValueError(f"Unknown encoding method: {method}")
        
        return NodeExecutionResult(
            outputs={
                "train": {**train_payload, "X": X_train_out},
                "test": {**test_payload, "X": X_test_out},
            }
        )

    def _exec_feature_scaling(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Feature Scaling and Normalization node - normalizes feature magnitudes.
        Leakage-free when train and test are connected: fit on train only, transform both.
        """
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        payload = inputs.get("dataframe")
        
        if train_payload is not None and test_payload is not None:
            # Train/test path: fit on train only, transform both (no leakage)
            return self._exec_feature_scaling_train_test(train_payload, test_payload, instance)
        if payload is not None:
            # Single dataframe path: fit_transform on full data (log leakage warning)
            logging.getLogger(__name__).warning(
                "Feature Scaling received a single dataframe. Statistics (mean/std/min/max) are learned from it. "
                "If this data is later split into train/test, that causes data leakage. "
                "For leakage-free pipelines: connect Train/Test Split outputs to this node's train and test inputs."
            )
            return self._exec_feature_scaling_single(payload, instance)
        raise ValueError("Feature Scaling requires either a single dataframe input or both train and test inputs.")
    
    def _exec_feature_scaling_single(self, payload: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Scale a single dataframe (fit_transform). Use when no train/test split available."""
        df: pd.DataFrame = payload["data"].copy()
        scaling_method = (instance.properties.get("scaling_method") or "standard").lower()
        columns_str = instance.properties.get("columns", "").strip()
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)
        exclude_binary = instance.properties.get("exclude_binary", "true").lower() == "true"
        if exclude_binary:
            binary_cols = [col for col in numeric_cols if df[col].nunique() == 2 and set(df[col].dropna().unique()).issubset({0, 1})]
            numeric_cols = [col for col in numeric_cols if col not in binary_cols]
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            numeric_cols = [col for col in numeric_cols if col in specified_cols]
        
        if not numeric_cols:
            return NodeExecutionResult(outputs={"dataframe": payload})
        
        df_processed = df.copy()
        if scaling_method == "standard":
            scaler = StandardScaler()
            df_processed[numeric_cols] = scaler.fit_transform(df_processed[numeric_cols])
        elif scaling_method == "minmax":
            scaler = MinMaxScaler()
            df_processed[numeric_cols] = scaler.fit_transform(df_processed[numeric_cols])
        elif scaling_method == "robust":
            scaler = RobustScaler()
            df_processed[numeric_cols] = scaler.fit_transform(df_processed[numeric_cols])
        elif scaling_method == "maxabs":
            scaler = MaxAbsScaler()
            df_processed[numeric_cols] = scaler.fit_transform(df_processed[numeric_cols])
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_processed,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )
    
    def _exec_feature_scaling_train_test(
        self, train_payload: Dict[str, Any], test_payload: Dict[str, Any], instance: NodeInstance
    ) -> NodeExecutionResult:
        """Scale train and test: fit on train only, transform both (no leakage)."""
        scaling_method = (instance.properties.get("scaling_method") or "standard").lower()
        columns_str = instance.properties.get("columns", "").strip()
        
        X_train = train_payload["X"]
        X_test = test_payload["X"]
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        if columns_str:
            specified = [c.strip() for c in columns_str.split(",") if c.strip()]
            numeric_cols = [c for c in numeric_cols if c in specified]
        exclude_binary = instance.properties.get("exclude_binary", "true").lower() == "true"
        if exclude_binary:
            binary = [c for c in numeric_cols if X_train[c].nunique() == 2 and set(X_train[c].dropna().unique()).issubset({0, 1})]
            numeric_cols = [c for c in numeric_cols if c not in binary]
        
        if not numeric_cols:
            return NodeExecutionResult(outputs={"train": train_payload, "test": test_payload})
        
        if scaling_method == "standard":
            scaler = StandardScaler()
        elif scaling_method == "minmax":
            scaler = MinMaxScaler()
        elif scaling_method == "robust":
            scaler = RobustScaler()
        elif scaling_method == "maxabs":
            scaler = MaxAbsScaler()
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")
        
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
        
        encoded_columns = train_payload.get("encoded_columns") or list(X_train.columns)
        preprocessors = list(train_payload.get("preprocessors", []))
        preprocessors.append({"type": "feature_scaling", "method": scaling_method, "object": scaler})
        
        return NodeExecutionResult(
            outputs={
                "train": {
                    "X": X_train_scaled,
                    "y": train_payload.get("y"),
                    "problem_type": train_payload.get("problem_type"),
                    "dataset_id": train_payload.get("dataset_id"),
                    "dataset_name": train_payload.get("dataset_name"),
                    "raw_schema": train_payload.get("raw_schema"),
                    "encoded_columns": encoded_columns,
                    "preprocessors": preprocessors,
                },
                "test": {
                    "X": X_test_scaled,
                    "y": test_payload.get("y"),
                    "problem_type": test_payload.get("problem_type"),
                    "dataset_id": test_payload.get("dataset_id"),
                    "dataset_name": test_payload.get("dataset_name"),
                    "raw_schema": test_payload.get("raw_schema"),
                    "encoded_columns": encoded_columns,
                    "preprocessors": preprocessors,
                },
            }
        )

    def _exec_saved_model_ref(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Saved Model node - loads model and outputs model payload only.
        Use the Predict node with Saved Model + test data to run predictions.
        """
        if self.model_store is None:
            raise ValueError("Model store not available")
        
        model_id = instance.properties.get("model_id")
        if not model_id:
            raise ValueError("Saved Model node missing model reference")
        
        meta = self.model_store.load_metadata(model_id)
        bundle = self.model_store.load_model_bundle(model_id)
        estimator = bundle.get("estimator")
        
        feature_names = []
        feature_schema_details = []
        if meta.feature_schema:
            for spec in meta.feature_schema:
                feature_names.append(spec.name)
                feature_schema_details.append({
                    "name": spec.name,
                    "kind": spec.kind,
                    "dtype": spec.dtype,
                    "options": spec.options,
                })
        
        target_column = None
        if meta.dataset_id and self.datasets:
            dataset_ref = self.datasets.get_dataset(meta.dataset_id)
            if dataset_ref and dataset_ref.target_column:
                target_column = dataset_ref.target_column
        
        feature_importances = {}
        if estimator is not None:
            if hasattr(estimator, 'feature_importances_'):
                importances = estimator.feature_importances_
                if feature_names and len(feature_names) == len(importances):
                    feature_importances = dict(zip(feature_names, [float(x) for x in importances]))
                else:
                    enc_cols = bundle.get("encoded_columns", [])
                    if enc_cols and len(enc_cols) == len(importances):
                        feature_importances = dict(zip(enc_cols, [float(x) for x in importances]))
                    else:
                        feature_importances = {f"feature_{i}": float(x) for i, x in enumerate(importances)}
            elif hasattr(estimator, 'coef_'):
                coef = estimator.coef_
                if hasattr(coef, 'ndim') and coef.ndim > 1:
                    coef = np.abs(coef).mean(axis=0)
                else:
                    coef = np.abs(coef)
                enc_cols = bundle.get("encoded_columns", [])
                if enc_cols and len(enc_cols) == len(coef):
                    feature_importances = dict(zip(enc_cols, [float(x) for x in coef]))
                elif feature_names and len(feature_names) == len(coef):
                    feature_importances = dict(zip(feature_names, [float(x) for x in coef]))
                else:
                    feature_importances = {f"feature_{i}": float(x) for i, x in enumerate(coef)}
        
        classes = None
        n_classes = None
        if estimator is not None and hasattr(estimator, 'classes_'):
            classes = [str(c) for c in estimator.classes_]
            n_classes = len(classes)
        
        hyperparameters = {}
        if estimator is not None and hasattr(estimator, 'get_params'):
            try:
                params = estimator.get_params(deep=False)
                hyperparameters = {
                    k: v for k, v in params.items()
                    if v is not None and isinstance(v, (int, float, str, bool))
                }
            except Exception:
                pass
        
        model_payload = {
            "estimator": estimator,
            "problem_type": meta.problem_type,
            "algorithm": meta.algorithm,
            "feature_names": feature_names,
            "feature_columns": feature_names,
            "feature_schema": feature_schema_details,
            "n_features": len(feature_names) if feature_names else None,
            "encoded_columns": bundle.get("encoded_columns", []),
            "preprocessors": bundle.get("preprocessors", []),
            "dataset_id": meta.dataset_id,
            "dataset_name": meta.dataset_name,
            "target_column": target_column,
            "model_id": model_id,
            "model_name": meta.name,
            "created_at": meta.created_at,
            "is_imported": meta.is_imported,
            "framework": meta.framework or "sklearn",
            "feature_importances": feature_importances,
            "classes": classes,
            "n_classes": n_classes,
            "hyperparameters": hyperparameters,
        }
        return NodeExecutionResult(outputs={"model": model_payload})
    
    def _exec_predict(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Run model prediction on test data. Drops target column from test data if present."""
        model_payload = inputs.get("model")
        if not model_payload or not isinstance(model_payload, dict):
            raise ValueError("Predict node requires a model input (e.g. from Saved Model)")
        estimator = model_payload.get("estimator")
        if estimator is None:
            raise ValueError("Predict node received a model with no estimator")

        test_payload = inputs.get("test_data")
        if not test_payload or not isinstance(test_payload, dict):
            raise ValueError("Predict node requires test_data input (dataframe)")
        df = test_payload.get("data")
        if df is None or not isinstance(df, pd.DataFrame):
            raise ValueError("Predict node requires test_data with a DataFrame")
        df = df.copy()

        # Drop target column if present so the model predicts from features only
        target_column = model_payload.get("target_column")
        if not target_column and test_payload.get("target"):
            target_column = test_payload.get("target")
        if not target_column:
            for name in ("target", "label", "y", "class", "outcome"):
                if name in df.columns:
                    target_column = name
                    break
        if target_column and target_column in df.columns:
            df = df.drop(columns=[target_column])

        # Prepare feature matrix: use saved-model encoding if available, else select feature columns
        encoded_columns = model_payload.get("encoded_columns", [])
        preprocessors = model_payload.get("preprocessors", [])
        feature_names = model_payload.get("feature_names") or model_payload.get("feature_columns")
        current_column_order = None  # list of column names in same order as X (for alignment)

        if encoded_columns or preprocessors:
            encoded = pd.get_dummies(df, drop_first=True)
            encoded = encoded.reindex(columns=encoded_columns, fill_value=0)
            current_column_order = list(encoded.columns)
            data = encoded
            for step in preprocessors:
                proc = step.get("object") if isinstance(step, dict) else None
                if proc is None:
                    continue
                transformed = proc.transform(data.values if isinstance(data, pd.DataFrame) else data)
                if isinstance(data, pd.DataFrame) and hasattr(transformed, "shape"):
                    if transformed.ndim == 2:
                        data = pd.DataFrame(transformed, columns=data.columns)
                    else:
                        data = transformed
                else:
                    data = transformed
            X = data.values if isinstance(data, pd.DataFrame) else data
        else:
            if not feature_names and hasattr(estimator, "feature_names_in_"):
                feature_names = list(estimator.feature_names_in_)
            if feature_names:
                missing = [c for c in feature_names if c not in df.columns]
                if missing:
                    raise ValueError(
                        f"Predict: test data is missing feature columns: {missing}. "
                        f"Model expects: {feature_names}"
                    )
                X = df[feature_names]
                current_column_order = list(feature_names)
            else:
                numeric = df.select_dtypes(include=[np.number])
                if numeric.empty:
                    raise ValueError("Predict: no numeric columns in test data and model has no feature list")
                X = numeric
                current_column_order = list(numeric.columns)
            if hasattr(X, "values"):
                X = X.values

        # Align to estimator's expected features (avoids shape mismatch when saved
        # encoded_columns had more columns than the model was actually fit on, e.g. target)
        if hasattr(estimator, "feature_names_in_"):
            expected = list(estimator.feature_names_in_)
            n_expected = len(expected)
            X = np.asarray(X)
            if X.ndim >= 2 and X.shape[1] != n_expected and current_column_order is not None:
                try:
                    col_list = list(current_column_order)
                    indices = []
                    for c in expected:
                        if c in col_list:
                            indices.append(col_list.index(c))
                        else:
                            raise ValueError(
                                f"Predict: model expects feature {c!r} not in prepared data. "
                                f"Prepared columns: {col_list!r}"
                            )
                    X = X[:, indices]
                except ValueError:
                    raise
            elif X.ndim >= 2 and X.shape[1] != n_expected:
                # No column names: take first n_expected columns as best-effort
                X = X[:, :n_expected]

        predictions = estimator.predict(X)
        if hasattr(predictions, "tolist"):
            pred_list = predictions.tolist()
        else:
            pred_list = list(predictions)

        problem_type = model_payload.get("problem_type") or "unknown"
        dataset_id = test_payload.get("dataset_id", "")
        dataset_name = test_payload.get("dataset_name", "Custom Dataset")
        model_name = model_payload.get("model_name", "Model")

        predictions_output = {
            "y_pred": predictions,
            "X_test": X,
            "problem_type": problem_type,
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "node_id": instance.node_id,
            "model_name": model_name,
            "predictions": pred_list,
            "is_custom_prediction": True,
        }
        return NodeExecutionResult(outputs={"predictions": predictions_output})

    def _exec_prediction_results(self, inputs: Dict[str, Any], instance: NodeInstance, graph: GraphModel) -> NodeExecutionResult:
        """Prediction Results is a sink node; it receives predictions from Predict node. No output."""
        return NodeExecutionResult(outputs={})

    def _exec_save_dataset(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Save Dataset node - saves dataframe to dataset manager."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Save Dataset requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        dataset_name = instance.properties.get("dataset_name", "").strip()
        if not dataset_name:
            dataset_name = f"Saved Dataset {uuid.uuid4().hex[:8]}"
        
        # Save to dataset manager
        target_column = payload.get("target")
        ref = self.datasets.save_dataframe(df, dataset_name, target_column)
        
        # Auto-analyze problem type if target column exists
        if target_column:
            self.datasets.analyze_problem_type(ref.dataset_id)
        
        # Pass through the dataframe unchanged
        return NodeExecutionResult(
            outputs={
                "dataframe": payload
            }
        )

    def _exec_split(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Train/Test Split requires dataframe input")
        df: pd.DataFrame = payload["data"]
        target_column = payload.get("target")
        problem_type = payload.get("problem_type")
        dataset_id = payload.get("dataset_id")
        test_size = float(instance.properties.get("test_size", 0.2))
        random_state = int(instance.properties.get("random_state", 42))
        
        # If target is specified, split X and y
        if target_column and target_column in df.columns:
            y = df[target_column]
            X = pd.get_dummies(df.drop(columns=[target_column]), drop_first=True)
            stratify = None
            if problem_type == "classification" and len(np.unique(y)) > 1:
                stratify = y

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify,
            )
            encoded_columns = list(X.columns)
        else:
            # No target specified - just split the dataframe rows
            # This allows downstream nodes to select target later
            train_df, test_df = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state
            )
            # Pass full dataframe as X, None as y
            X_train = train_df
            X_test = test_df
            y_train = None
            y_test = None
            encoded_columns = []

        base_payload = {
            "problem_type": problem_type,
            "dataset_id": dataset_id,
            "dataset_name": payload.get("dataset_name", ""),
            "raw_schema": payload.get("raw_schema", []),
            "encoded_columns": encoded_columns,
            "preprocessors": list(payload.get("preprocessors", [])),
            "target_column": target_column, # Pass target info if available
        }
        if payload.get("image_mode") is True:
            base_payload["image_mode"] = True
            if payload.get("image_size") is not None:
                base_payload["image_size"] = payload["image_size"]
            if payload.get("channels") is not None:
                base_payload["channels"] = payload["channels"]
        return NodeExecutionResult(
            outputs={
                "train": {
                    "X": X_train,
                    "y": y_train,
                    **base_payload,
                },
                "test": {
                    "X": X_test,
                    "y": y_test,
                    **base_payload,
                },
            }
        )

    def _exec_data_split(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Data Split/Merge node: splits one input to N outputs or merges N inputs to one output."""
        merge_mode = instance.properties.get("merge_mode", "false") == "true"
        
        if merge_mode:
            # MERGE MODE: Merge multiple dataset inputs by column (aligned rows)
            effective_inputs = instance.get_effective_inputs()
            collected_data = []

            for input_spec in effective_inputs:
                if input_spec.direction != PortDirection.INPUT:
                    continue
                data = inputs.get(input_spec.name)
                if data is None:
                    continue
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and "data" in item:
                            collected_data.append(item)
                elif isinstance(data, dict) and "data" in data:
                    collected_data.append(data)

            if not collected_data:
                raise ValueError("Data Merge requires at least one connected input")

            if len(collected_data) == 1:
                merged_output = collected_data[0]
            else:
                merged_output = self._merge_dataset_payloads_by_columns(collected_data)

            return NodeExecutionResult(outputs={"output": merged_output})
        
        else:
            # SPLIT MODE: Duplicate one input to N outputs
            # Get input from any input port
            input_data = inputs.get("input")
            if input_data is None:
                # Try to get any input value
                for value in inputs.values():
                    if value is not None:
                        input_data = value
                        break
            
            if input_data is None:
                raise ValueError("Data Split requires input")
            
            # Get dynamic outputs from instance
            effective_outputs = instance.get_effective_outputs()
            outputs = {}
            
            # Duplicate the input data to each output
            for output_spec in effective_outputs:
                if output_spec.direction == PortDirection.OUTPUT:
                    # Create a copy of the input data
                    if isinstance(input_data, dict):
                        # For dataframe/train/test payloads, deep copy the dictionary
                        outputs[output_spec.name] = {}
                        for k, v in input_data.items():
                            if isinstance(v, pd.DataFrame):
                                outputs[output_spec.name][k] = v.copy()
                            elif isinstance(v, pd.Series):
                                outputs[output_spec.name][k] = v.copy()
                            elif isinstance(v, (list, tuple)):
                                outputs[output_spec.name][k] = list(v)
                            else:
                                outputs[output_spec.name][k] = v
                    elif isinstance(input_data, pd.DataFrame):
                        outputs[output_spec.name] = input_data.copy()
                    elif isinstance(input_data, pd.Series):
                        outputs[output_spec.name] = input_data.copy()
                    else:
                        # For other types, just copy the reference
                        outputs[output_spec.name] = input_data
            
            return NodeExecutionResult(outputs=outputs)

    def _merge_dataset_payloads_by_columns(self, payloads: list[dict]) -> dict:
        """Merge dataset payloads by column, aligned by row identifiers."""
        if not payloads:
            raise ValueError("No dataset inputs to merge")

        base_payload = payloads[0]
        base_df: pd.DataFrame = base_payload["data"]
        base_target = base_payload.get("target")
        if base_target and base_target not in base_df.columns:
            raise ValueError(f"Target column '{base_target}' not found in base dataset")

        # Determine alignment key: prefer index if identical, else common id column
        use_index = True
        base_index = base_df.index
        for p in payloads[1:]:
            df = p["data"]
            if len(df) != len(base_df) or not df.index.equals(base_index):
                use_index = False
                break

        key_column = None
        if not use_index:
            candidate_keys = ["id", "Id", "ID", "row_id", "RowID"]
            common_cols = set(base_df.columns)
            for p in payloads[1:]:
                common_cols &= set(p["data"].columns)
            for c in candidate_keys:
                if c in common_cols:
                    key_column = c
                    break
            if key_column is None:
                raise ValueError("Data Merge requires matching row identifiers (aligned index or common id column)")

        # Build merged dataframe by columns
        merged = base_df.copy()
        seen_columns = set(merged.columns)
        base_key_values = merged.index if use_index else merged[key_column]

        for idx, p in enumerate(payloads[1:], start=2):
            df = p["data"]
            target = p.get("target")
            if base_target or target:
                if base_target != target:
                    raise ValueError("Data Merge requires the same target column in all inputs")
                if target and target not in df.columns:
                    raise ValueError(f"Target column '{target}' not found in dataset {idx}")

            if use_index:
                if len(df) != len(base_df) or not df.index.equals(base_index):
                    raise ValueError("Data Merge requires aligned row indices across inputs")
                aligned_df = df
            else:
                if key_column not in df.columns:
                    raise ValueError(f"Data Merge requires key column '{key_column}' in dataset {idx}")
                if not df[key_column].equals(base_key_values):
                    # Align by key column
                    aligned_df = df.set_index(key_column).reindex(base_key_values).reset_index()
                    if aligned_df[key_column].isna().any():
                        raise ValueError("Data Merge could not align rows by key column")
                else:
                    aligned_df = df

            # Merge columns; drop duplicates if identical, error if conflicting
            for col in aligned_df.columns:
                if col == key_column and col not in merged.columns:
                    merged[col] = aligned_df[col].values
                    seen_columns.add(col)
                    continue
                if col in seen_columns:
                    # Check for duplicate column values
                    if merged[col].equals(aligned_df[col]):
                        continue
                    raise ValueError(f"Duplicate column '{col}' has conflicting values across inputs")
                merged[col] = aligned_df[col].values
                seen_columns.add(col)

        # Preserve column order: base columns first, then new columns in insertion order
        return {
            "data": merged,
            "target": base_target,
            "problem_type": base_payload.get("problem_type"),
            "dataset_id": None,
            "dataset_name": "Merged(" + ", ".join([p.get("dataset_name", "Dataset") for p in payloads]) + ")",
            "raw_schema": base_payload.get("raw_schema"),
            "preprocessors": base_payload.get("preprocessors", []),
        }

    def _exec_combine_datasets(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Combine Datasets node: concatenate multiple datasets with schema checks and optional shuffle."""
        # Collect dataset inputs
        payloads: list[dict] = []
        effective_inputs = instance.get_effective_inputs()
        for input_spec in effective_inputs:
            if input_spec.direction != PortDirection.INPUT:
                continue
            value = inputs.get(input_spec.name)
            if value is None:
                continue
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and "data" in item:
                        payloads.append(item)
            elif isinstance(value, dict) and "data" in value:
                payloads.append(value)

        # Fallback: scan all inputs if dynamic ports didn't match
        if not payloads:
            for value in inputs.values():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict) and "data" in item:
                            payloads.append(item)
                elif isinstance(value, dict) and "data" in value:
                    payloads.append(value)

        if len(payloads) < 2:
            raise ValueError("Combine Datasets requires at least two dataset inputs")

        # Properties
        shuffle = (instance.properties.get("shuffle", "false") or "false").lower() == "true"
        try:
            shuffle_strength = float(instance.properties.get("shuffle_strength", "1.0"))
        except (ValueError, TypeError):
            shuffle_strength = 1.0
        shuffle_strength = max(0.0, min(1.0, shuffle_strength))
        try:
            random_seed = int(float(instance.properties.get("random_seed", "42")))
        except (ValueError, TypeError):
            random_seed = 42
        drop_duplicates = (instance.properties.get("drop_duplicates", "false") or "false").lower() == "true"
        reset_index = (instance.properties.get("reset_index", "true") or "true").lower() == "true"
        keep_source = (instance.properties.get("keep_source", "false") or "false").lower() == "true"
        source_column = (instance.properties.get("source_column", "_source") or "_source").strip()

        # Validate schemas and align columns
        base_payload = payloads[0]
        base_df: pd.DataFrame = base_payload["data"]
        base_target = base_payload.get("target")
        if base_target and base_target not in base_df.columns:
            raise ValueError(f"Target column '{base_target}' not found in base dataset")

        # Determine feature columns order
        if base_target and base_target in base_df.columns:
            base_feature_cols = [c for c in base_df.columns if c != base_target]
            ordered_cols = base_feature_cols + [base_target]
        else:
            base_feature_cols = list(base_df.columns)
            ordered_cols = list(base_df.columns)

        dfs: list[pd.DataFrame] = []
        dataset_names: list[str] = []
        preprocessors: list = []
        for idx, payload in enumerate(payloads, start=1):
            df: pd.DataFrame = payload["data"]
            target = payload.get("target")

            if base_target or target:
                if base_target != target:
                    raise ValueError("Combine Datasets requires the same target column in all inputs")
                if target and target not in df.columns:
                    raise ValueError(f"Target column '{target}' not found in dataset {idx}")

            # Feature columns check
            if target and target in df.columns:
                feature_cols = [c for c in df.columns if c != target]
            else:
                feature_cols = list(df.columns)

            if set(feature_cols) != set(base_feature_cols):
                raise ValueError("Combine Datasets requires identical feature columns across inputs")

            # Align column order to base
            df_aligned = df.copy()
            df_aligned = df_aligned[ordered_cols]

            if keep_source:
                if not source_column:
                    raise ValueError("Source column name cannot be empty")
                if source_column in df_aligned.columns:
                    raise ValueError(f"Source column '{source_column}' already exists in dataset {idx}")
                name = payload.get("dataset_name") or f"Dataset{idx}"
                df_aligned[source_column] = name
                dataset_names.append(str(name))
            else:
                dataset_names.append(payload.get("dataset_name") or f"Dataset{idx}")

            if isinstance(payload.get("preprocessors"), list):
                preprocessors.extend(payload.get("preprocessors"))

            dfs.append(df_aligned)

        combined = pd.concat(dfs, ignore_index=reset_index)

        if drop_duplicates:
            combined = combined.drop_duplicates()
            if reset_index:
                combined = combined.reset_index(drop=True)

        # Shuffle rows (strength controls fraction of rows shuffled)
        if shuffle and shuffle_strength > 0 and len(combined) > 1:
            rng = np.random.default_rng(random_seed)
            n = len(combined)
            if shuffle_strength >= 1.0:
                order = rng.permutation(n)
            else:
                k = max(1, int(n * shuffle_strength))
                subset = rng.choice(n, size=k, replace=False)
                shuffled_subset = rng.permutation(subset)
                order = np.arange(n)
                order[subset] = shuffled_subset
            combined = combined.iloc[order]
            if reset_index:
                combined = combined.reset_index(drop=True)

        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": combined,
                    "target": base_target,
                    "problem_type": base_payload.get("problem_type"),
                    "dataset_id": None,
                    "dataset_name": "Combined(" + ", ".join(dataset_names) + ")",
                    "raw_schema": base_payload.get("raw_schema"),
                    "preprocessors": preprocessors or base_payload.get("preprocessors", []),
                }
            }
        )

    def _exec_schema_converter(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Convert target dataset schema to match reference dataset schema."""
        ref_payload = inputs.get("reference_data")
        target_payload = inputs.get("target_data")
        
        if ref_payload is None:
            raise ValueError("Schema Converter requires Reference Dataset (Input A)")
        if target_payload is None:
            raise ValueError("Schema Converter requires Target Dataset (Input B)")
            
        ref_df = ref_payload["data"]
        target_df = target_payload["data"]
        
        if len(ref_df.columns) != len(target_df.columns):
            raise ValueError(
                f"Schema Mismatch: Reference has {len(ref_df.columns)} columns, "
                f"Target has {len(target_df.columns)} columns. Column counts must be identical for conversion."
            )
            
        # Create a new dataframe for output, starting with target data
        out_df = target_df.copy()
        new_columns = []
        
        # Validate and convert column by column
        for i in range(len(ref_df.columns)):
            ref_col_name = ref_df.columns[i]
            target_col_name = target_df.columns[i]
            
            ref_dtype = ref_df.dtypes.iloc[i]
            target_dtype = target_df.dtypes.iloc[i]
            
            # Basic domain compatibility check
            is_ref_numeric = pd.api.types.is_numeric_dtype(ref_dtype)
            is_target_numeric = pd.api.types.is_numeric_dtype(target_dtype)
            
            if is_ref_numeric != is_target_numeric:
                # Allow int vs float, but not number vs object/string
                # Strict validation as requested
                raise ValueError(
                    f"Domain Incompatibility at column index {i}: "
                    f"Reference column '{ref_col_name}' is {ref_dtype} (Numeric={is_ref_numeric}), "
                    f"but Target column '{target_col_name}' is {target_dtype} (Numeric={is_target_numeric}). "
                    f"Data domains must be compatible."
                )
            
            new_columns.append(ref_col_name)
            
            # Cast type explicitly to match reference
            # Use try-except to catch conversion errors (e.g. overflow, or safe cast issues)
            try:
                if is_ref_numeric:
                    # For numeric, simple cast usually works unless overflow
                    out_df[target_col_name] = out_df[target_col_name].astype(ref_dtype)
                else:
                    # For non-numeric (object/category), ensure type matches
                    out_df[target_col_name] = out_df[target_col_name].astype(ref_dtype)
            except Exception as e:
                raise ValueError(
                    f"Type Conversion Failed at column index {i} ('{target_col_name}' -> '{ref_col_name}'): "
                    f"Could not cast {target_dtype} to {ref_dtype}. Details: {str(e)}"
                )

        # Rename columns to match reference schema perfectly
        out_df.columns = new_columns
        
        # Construct output payload
        output_payload = {
            "data": out_df,
            # Inherit key metadata from Reference (Input A) to ensure downstream compatibility
            "target": ref_payload.get("target"),
            "problem_type": ref_payload.get("problem_type"),
            # Dataset ID is essentially new, but tracking source helps
            "dataset_id": None, 
            "dataset_name": f"Converted({target_payload.get('dataset_name', 'Target')})",
            "raw_schema": ref_payload.get("raw_schema"), # Schema is now strictly Reference's
            "preprocessors": target_payload.get("preprocessors", []) + ["SchemaConverter"],
        }
        
        return NodeExecutionResult(outputs={"output": output_payload})

    def _exec_spawn(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Spawn node: wireless data passing within the same tab.
        
        Spawn mode (use_mode=false): 
            Accepts any input, stores it in the spawn store keyed by channel ID,
            and passes it through.
        Spawn Use mode (use_mode=true):
            Retrieves data from the spawn store by channel ID and outputs it.
        """
        use_mode = instance.properties.get("use_mode", "false") == "true"
        channel = instance.properties.get("spawn_channel", "1").strip()
        
        if not channel:
            raise ValueError("Spawn node requires a Channel ID")
        
        if use_mode:
            # ── Spawn Use mode: retrieve from store ──
            if channel not in self._spawn_store:
                raise ValueError(
                    f"Spawn Use #{channel}: No data found for channel '{channel}'. "
                    f"Make sure a Spawn node with the same Channel ID has been executed first. "
                    f"Available channels: {list(self._spawn_store.keys()) or 'none'}"
                )
            
            stored_data = self._spawn_store[channel]
            return NodeExecutionResult(outputs={"output": stored_data})
        else:
            # ── Spawn mode: store and passthrough ──
            input_data = inputs.get("input")
            if input_data is None:
                raise ValueError(
                    f"Spawn #{channel}: No input data received. "
                    f"Connect a node to the input port."
                )
            
            # Store in spawn store for later retrieval by Spawn Use nodes
            self._spawn_store[channel] = input_data
            
            # Pass through the data so downstream nodes can still use it
            return NodeExecutionResult(outputs={"passthrough": input_data})

    def _exec_balancer(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Balance classes using train data only. Leakage-free: fit_resample is applied only to train; test is not used."""
        train_payload = inputs.get("train")
        if train_payload is None:
            raise ValueError("Data Balancer requires train input")
        method = (instance.properties.get("method") or "none").lower()
        random_state = int(instance.properties.get("random_state", 42))
        
        if method in ("none", "", "off"):
            outputs = {"train": train_payload}
        else:
            X = train_payload["X"]
            y = train_payload["y"]
            
            # If y is None (target not split upstream), try to get from node properties
            if y is None and X is not None:
                target_col = instance.properties.get("target_column")
                if target_col and target_col in X.columns:
                    y = X[target_col]
                    X = X.drop(columns=[target_col])
                    # Update X to be features only, but we prefer not to mutate original payload dict immediately
                    # We will construct new payload at end anyway
            
            if X is None or y is None:
                raise ValueError(f"{method.upper()} requires both features and labels. Please select Target Column in this node.")
            
            # Initialize resampler based on method (lazy import to avoid importing
            # all imblearn samplers at module import time)
            from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN, BorderlineSMOTE
            from imblearn.under_sampling import RandomUnderSampler, EditedNearestNeighbours, TomekLinks
            from imblearn.combine import SMOTETomek, SMOTEENN

            # Initialize resampler based on method
            resampler = None
            
            if method == "smote":
                resampler = SMOTE(random_state=random_state)
            elif method == "random_oversampling":
                resampler = RandomOverSampler(random_state=random_state)
            elif method == "random_undersampling":
                resampler = RandomUnderSampler(random_state=random_state)
            elif method == "adasyn":
                resampler = ADASYN(random_state=random_state)
            elif method == "borderline_smote":
                resampler = BorderlineSMOTE(random_state=random_state)
            elif method == "tomek_links":
                resampler = TomekLinks()
            elif method == "edited_nearest_neighbours":
                resampler = EditedNearestNeighbours()
            elif method == "smote_tomek":
                resampler = SMOTETomek(random_state=random_state)
            elif method == "smote_enn":
                resampler = SMOTEENN(random_state=random_state)
            elif method == "select":
                raise ValueError("Please select a balancing method for the Data Balancer node.")
            else:
                raise ValueError(f"Unknown balancing method: {method}")
            
            # Apply resampling
            X_res, y_res = resampler.fit_resample(X, y)
            
            # Preserve DataFrame/Series types
            if isinstance(X, pd.DataFrame):
                X_res = pd.DataFrame(X_res, columns=X.columns)
            if isinstance(y, pd.Series):
                y_res = pd.Series(y_res, name=y.name)
            
            outputs = {
                "train": {
                    "X": X_res,
                    "y": y_res,
                    "problem_type": train_payload.get("problem_type"),
                    "dataset_id": train_payload.get("dataset_id"),
                    "dataset_name": train_payload.get("dataset_name"),
                    "raw_schema": train_payload.get("raw_schema"),
                    "encoded_columns": train_payload.get("encoded_columns"),
                    "preprocessors": train_payload.get("preprocessors"),
                }
            }
        
        if "test" in inputs:
            outputs["test"] = inputs["test"]
        
        # Create combined balanced dataframe output
        # Combine balanced train with test (if available) into a single dataframe
        train_out = outputs.get("train", train_payload)
        X_train = train_out.get("X") if isinstance(train_out, dict) else train_out
        y_train = train_out.get("y") if isinstance(train_out, dict) else None
        
        # Build combined dataframe
        if isinstance(X_train, pd.DataFrame) and y_train is not None:
            # Add target column to features
            target_name = y_train.name if hasattr(y_train, 'name') and y_train.name else "target"
            combined_train = X_train.copy()
            combined_train[target_name] = y_train.values if hasattr(y_train, 'values') else y_train
            
            # If test data exists, combine it too
            if "test" in inputs and inputs["test"] is not None:
                test_payload = inputs["test"]
                X_test = test_payload.get("X") if isinstance(test_payload, dict) else test_payload
                y_test = test_payload.get("y") if isinstance(test_payload, dict) else None
                
                if isinstance(X_test, pd.DataFrame):
                    combined_test = X_test.copy()
                    if y_test is not None:
                        combined_test[target_name] = y_test.values if hasattr(y_test, 'values') else y_test
                    
                    # Concatenate train and test
                    combined_df = pd.concat([combined_train, combined_test], ignore_index=True)
                else:
                    combined_df = combined_train
            else:
                combined_df = combined_train
            
            outputs["dataframe"] = {
                "data": combined_df,
                "problem_type": train_payload.get("problem_type"),
                "dataset_id": train_payload.get("dataset_id"),
                "dataset_name": train_payload.get("dataset_name"),
                "raw_schema": train_payload.get("raw_schema"),
            }
        else:
            # Fallback: just pass through train as dataframe
            outputs["dataframe"] = train_out
        
        return NodeExecutionResult(outputs=outputs)

    def _prepare_model_data(
        self,
        instance: NodeInstance,
        payload: Dict[str, Any],
        target_col: Optional[str | list[str]] = None,
        is_test: bool = False,
    ) -> tuple[pd.DataFrame, pd.Series | pd.DataFrame | None, str | None, str | None]:
        """
        Helper to prepare X and y for ML models.
        Handles:
        1. Target selection (from payload or node properties)
        2. Splitting X and y if payload has full dataframe
        3. Encoding categorical variables if X is raw
        """
        df_or_X = payload.get("X") if "X" in payload else payload.get("data")
        y = payload.get("y")
        
        # Determine target column - require explicit selection in ML node for training
        if not target_col:
            # For training, require explicit target selection in node properties
            # Don't allow fallback to payload target (which might be from dataset's stored target)
            if not is_test:
                target_col = instance.properties.get("target_column")
                if not target_col or target_col.strip() == "":
                    node_name = instance.definition.display_name
                    raise ValueError(
                        f"Target feature must be explicitly selected in the '{node_name}' node properties. "
                        f"Please select a target column from the dropdown menu in the node settings."
                    )
            else:
                # For test data, allow fallback to payload target
                target_col = instance.properties.get("target_column") or payload.get("target_column")
        
        # Determine problem type
        problem_type = instance.properties.get("problem_type") or payload.get("problem_type")
        
        # If we have y, we assume X is already separated (e.g. from split node with target)
        if y is not None:
            return df_or_X, y, problem_type, target_col

        # If we don't have y, we must have a target column to split
        if target_col:
            if isinstance(target_col, list):
                missing = [col for col in target_col if col not in df_or_X.columns]
                if missing:
                    if not is_test:
                        node_name = instance.definition.display_name
                        raise ValueError(
                            f"Target columns {missing} not found in training data for '{node_name}'. "
                            f"Available columns: {list(df_or_X.columns)[:10]}{'...' if len(df_or_X.columns) > 10 else ''}"
                        )
                    X = df_or_X
                    y = None
                else:
                    y = df_or_X[target_col]
                    X = df_or_X.drop(columns=target_col)
            elif target_col in df_or_X.columns:
                y = df_or_X[target_col]
                X = df_or_X.drop(columns=[target_col])
            else:
                # If no target column, we can't train. But for prediction (is_test=True), we might not need y.
                if not is_test:
                    node_name = instance.definition.display_name
                    raise ValueError(
                        f"Target column '{target_col}' not found in training data. "
                        f"Available columns: {list(df_or_X.columns)[:10]}{'...' if len(df_or_X.columns) > 10 else ''}"
                    )
                X = df_or_X
                y = None
        else:
            # If no target column, we can't train. But for prediction (is_test=True), we might not need y.
            if not is_test:
                node_name = instance.definition.display_name
                if not target_col:
                    raise ValueError(
                        f"Target feature must be explicitly selected in the '{node_name}' node properties. "
                        f"Please select a target column from the dropdown menu in the node settings."
                    )
                else:
                    raise ValueError(
                        f"Target column '{target_col}' not found in training data. "
                        f"Available columns: {list(df_or_X.columns)[:10]}{'...' if len(df_or_X.columns) > 10 else ''}"
                    )
            X = df_or_X
            y = None

        # Auto-encoding for raw data
        # Check if we need to encode (if there are object columns)
        object_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if object_cols:
            # IMPORTANT: Drop high-cardinality columns to prevent memory explosion
            # Columns with too many unique values (like IDs, names, URLs) will create
            # massive one-hot encoded matrices that can exceed memory limits
            MAX_CARDINALITY = 100  # Max unique values for one-hot encoding
            
            high_cardinality_cols = []
            low_cardinality_cols = []
            
            for col in object_cols:
                n_unique = X[col].nunique()
                if n_unique > MAX_CARDINALITY:
                    high_cardinality_cols.append(col)
                else:
                    low_cardinality_cols.append(col)
            
            # Drop high-cardinality columns (they're usually IDs or free text, not useful for ML)
            if high_cardinality_cols:
                import logging
                logging.warning(
                    f"Dropping {len(high_cardinality_cols)} high-cardinality columns "
                    f"(>{MAX_CARDINALITY} unique values): {high_cardinality_cols[:5]}"
                    f"{'...' if len(high_cardinality_cols) > 5 else ''}"
                )
                X = X.drop(columns=high_cardinality_cols)
            
            # One-hot encode remaining low-cardinality categorical columns
            if low_cardinality_cols:
                X = pd.get_dummies(X, columns=low_cardinality_cols, drop_first=True)
            
        return X, y, problem_type, target_col

    def _effective_params(self, instance: NodeInstance, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge instance.properties with optional inputs['parameters'] for tuning."""
        effective = dict(instance.properties)
        params = inputs.get("parameters")
        if isinstance(params, dict):
            effective.update(params)
        return effective

    def _record_property_updates_if_tuned(self, instance: NodeInstance, effective: Dict[str, Any], inputs: Dict[str, Any]) -> None:
        """If this node received parameters input (from tuner), record effective params for UI sync after run."""
        params = inputs.get("parameters")
        if not isinstance(params, dict) or len(params) == 0:
            return
        # Map tuner param names to node property names (e.g. CatBoost uses iterations/depth/random_seed)
        key_aliases = {"n_estimators": "iterations", "max_depth": "depth", "random_state": "random_seed"}
        updates = {}
        for k in instance.properties:
            v = None
            if k in effective:
                v = effective[k]
            elif k in key_aliases and key_aliases[k] in effective:
                v = effective[key_aliases[k]]
            if v is not None:
                updates[k] = str(v) if not isinstance(v, str) else v
        if updates:
            self._pending_property_updates[instance.node_id] = updates

    def _exec_random_forest(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Random Forest requires train/test data")

        effective = self._effective_params(instance, inputs)
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        # If problem type not set in payload or instance, default to classification
        if not problem_type:
             problem_type = "classification"

        n_estimators = int(effective.get("n_estimators", 200))
        max_depth = effective.get("max_depth")
        random_state = int(effective.get("random_state", 42))
        
        # Use GPU if available and requested
        if self.device == "gpu" and CUML_IMPORTED and cuml is not None:
            from cuml.ensemble import RandomForestClassifier as cuRFClassifier  # type: ignore[import-untyped]
            from cuml.ensemble import RandomForestRegressor as cuRFRegressor  # pyright: ignore[reportMissingImports]
            
            X_train_gpu = self._convert_to_gpu(X_train)
            y_train_gpu = self._convert_to_gpu(y_train)
            X_test_gpu = self._convert_to_gpu(X_test)
            
            if problem_type == "regression":
                model = cuRFRegressor(
                    n_estimators=n_estimators,
                    max_depth=None if max_depth in (None, "", "None") else int(max_depth),
                    random_state=random_state,
                )
            else:
                model = cuRFClassifier(
                    n_estimators=n_estimators,
                    max_depth=None if max_depth in (None, "", "None") else int(max_depth),
                    random_state=random_state,
                )
            model.fit(X_train_gpu, y_train_gpu)
            predictions_gpu = model.predict(X_test_gpu)
            predictions = self._convert_to_cpu(predictions_gpu)
        else:
            if problem_type == "regression":
                from sklearn.ensemble import RandomForestRegressor
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=None if max_depth in (None, "", "None") else int(max_depth),
                    random_state=random_state,
                )
            else:
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=None if max_depth in (None, "", "None") else int(max_depth),
                    random_state=random_state,
                )
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            
        model_payload = {
            "estimator": model,
            "X_test": X_test,  # Store test features for graph generation
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": list(X_train.columns) if hasattr(X_train, "columns") else [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "RandomForest" + ("Regressor" if problem_type == "regression" else "Classifier"),
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "RandomForest")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_svm(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("SVM requires train/test data")
        effective = self._effective_params(instance, inputs)
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        if not problem_type:
             problem_type = "classification"

        kernel = effective.get("kernel", "rbf")
        c = float(effective.get("c", "1.0"))
        gamma_str = effective.get("gamma", "scale")
        gamma = gamma_str if gamma_str in ("scale", "auto") else float(gamma_str)
        random_state = int(effective.get("random_state", 42))
        
        # Use GPU if available and requested
        if self.device == "gpu" and CUML_IMPORTED and cuml is not None:
            from cuml.svm import SVC as cuSVC, SVR as cuSVR  # type: ignore[import-untyped]
            X_train_gpu = self._convert_to_gpu(X_train)
            y_train_gpu = self._convert_to_gpu(y_train)
            X_test_gpu = self._convert_to_gpu(X_test)
            
            if problem_type == "regression":
                model = cuSVR(kernel=kernel, C=c, gamma=gamma)
            else:
                model = cuSVC(kernel=kernel, C=c, gamma=gamma, probability=True)
            
            model.fit(X_train_gpu, y_train_gpu)
            predictions_gpu = model.predict(X_test_gpu)
            predictions = self._convert_to_cpu(predictions_gpu)
        else:
            # Lazy-import sklearn SVC/SVR only when an SVM node executes
            from sklearn.svm import SVC, SVR
            if problem_type == "regression":
                model = SVR(kernel=kernel, C=c, gamma=gamma)
            else:
                model = SVC(kernel=kernel, C=c, gamma=gamma, random_state=random_state, probability=True)
            
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
        
        model_payload = {
            "estimator": model,
            "X_test": X_test,  # Store test features for graph generation
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": list(X_train.columns) if hasattr(X_train, "columns") else [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "SVM",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "SVM")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_logistic_regression(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Logistic Regression requires train/test data")
        effective = self._effective_params(instance, inputs)
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        c = float(effective.get("c", "1.0"))
        max_iter = int(effective.get("max_iter", "1000"))
        random_state = int(effective.get("random_state", 42))
        
        # Use GPU if available and requested
        if self.device == "gpu" and CUML_IMPORTED and cuml is not None:
            from cuml.linear_model import LogisticRegression as cuLogisticRegression  # type: ignore[import-untyped]
            X_train_gpu = self._convert_to_gpu(X_train)
            y_train_gpu = self._convert_to_gpu(y_train)
            X_test_gpu = self._convert_to_gpu(X_test)
            
            model = cuLogisticRegression(C=c, max_iter=max_iter)
            model.fit(X_train_gpu, y_train_gpu)
            predictions_gpu = model.predict(X_test_gpu)
            predictions = self._convert_to_cpu(predictions_gpu)
        else:
            model = LogisticRegression(C=c, max_iter=max_iter, random_state=random_state)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
        
        model_payload = {
            "estimator": model,
            "X_test": X_test,  # Store test features for graph generation
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": "classification",
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": list(X_train.columns) if hasattr(X_train, "columns") else [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "LogisticRegression",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "LogisticRegression")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_linear_regression(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Linear Regression requires train/test data")
        effective = self._effective_params(instance, inputs)
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        # Get parameters
        degree = int(effective.get("degree", "1") or "1")
        solver = effective.get("solver", "normal").lower()
        loss = effective.get("loss", "squared_error").lower()
        regularization = effective.get("regularization", "none").lower()
        alpha = float(effective.get("alpha", "1.0") or "1.0")
        l1_ratio = float(effective.get("l1_ratio", "0.5") or "0.5")  # For elasticnet
        fit_intercept = effective.get("fit_intercept", "true").lower() == "true"
        max_iter = int(effective.get("max_iter", "1000") or "1000")
        learning_rate = effective.get("learning_rate", "constant").lower()
        learning_rate_init = float(effective.get("learning_rate_init", "0.01") or "0.01")
        random_state = int(effective.get("random_state", "42") or "42")
        tol = float(effective.get("tolerance", "1e-3") or "1e-3")
        include_bias = effective.get("include_bias", "true").lower() == "true"
        interaction_only = effective.get("interaction_only", "false").lower() == "true"
        
        # Apply polynomial features if degree > 1
        poly_transformer = None
        preprocessors = list(train_payload.get("preprocessors", []))
        
        if degree > 1:
            poly_transformer = PolynomialFeatures(
                degree=degree,
                include_bias=include_bias,
                interaction_only=interaction_only
            )
            X_train_poly = poly_transformer.fit_transform(X_train)
            X_test_poly = poly_transformer.transform(X_test)
            preprocessors.append({"type": "polynomial_features", "object": poly_transformer})
        else:
            X_train_poly = X_train
            X_test_poly = X_test
        
        # Determine algorithm name for display
        if degree > 1:
            algorithm_name = "Polynomial Regression"
        else:
            algorithm_name = "Linear Regression"
        
        # Build model based on solver
        if solver == "sgd":
            # Use SGDRegressor for gradient descent
            penalty_map = {
                "none": None,
                "l1": "l1",
                "l2": "l2",
                "elasticnet": "elasticnet"
            }
            penalty = penalty_map.get(regularization, None)
            
            # Map loss functions
            loss_map = {
                "squared_error": "squared_error",
                "huber": "huber",
                "epsilon_insensitive": "epsilon_insensitive",
                "squared_epsilon_insensitive": "squared_epsilon_insensitive"
            }
            sgd_loss = loss_map.get(loss, "squared_error")
            
            model = SGDRegressor(
                loss=sgd_loss,
                penalty=penalty,
                alpha=alpha if penalty else 0.0,
                l1_ratio=l1_ratio if penalty == "elasticnet" else 0.0,
                fit_intercept=fit_intercept,
                max_iter=max_iter,
                learning_rate=learning_rate,
                eta0=learning_rate_init,
                random_state=random_state,
                tol=tol,
                early_stopping=False
            )
        else:
            # Use normal equation or regularized regression
            if regularization == "ridge" or regularization == "l2":
                model = Ridge(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, random_state=random_state)
            elif regularization == "lasso" or regularization == "l1":
                model = Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, random_state=random_state)
            elif regularization == "elasticnet":
                model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, random_state=random_state)
            else:
                # Standard LinearRegression (normal equation / least squares)
                # Use GPU if available and requested
                if self.device == "gpu" and CUML_IMPORTED and cuml is not None:
                    from cuml.linear_model import LinearRegression as cuLinearRegression  # type: ignore[import-untyped]
                    X_train_gpu = self._convert_to_gpu(X_train_poly)
                    y_train_gpu = self._convert_to_gpu(y_train)
                    X_test_gpu = self._convert_to_gpu(X_test_poly)
                    
                    model = cuLinearRegression(fit_intercept=fit_intercept)
                    model.fit(X_train_gpu, y_train_gpu)
                    predictions_gpu = model.predict(X_test_gpu)
                    predictions = self._convert_to_cpu(predictions_gpu)
                    
                    model_payload = {
                        "estimator": model,
                        "y_true": y_test,
                        "y_pred": predictions,
                        "problem_type": "regression",
                        "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
                        "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
                        "raw_schema": train_payload.get("raw_schema"),
                        "encoded_columns": list(X_train.columns) if hasattr(X_train, "columns") else [],
                        "preprocessors": preprocessors,
                        "algorithm": algorithm_name,
                        "X_test": X_test,
                    }
                    self._record_property_updates_if_tuned(instance, effective, inputs)
                    self._save_model_if_requested(instance, model_payload, algorithm_name)
                    return NodeExecutionResult(outputs={"model": model_payload})
                
                model = LinearRegression(fit_intercept=fit_intercept)
        
        # Fit model (CPU path)
        model.fit(X_train_poly, y_train)
        predictions = model.predict(X_test_poly)
        
        model_payload = {
            "estimator": model,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": "regression",
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": list(X_train.columns) if hasattr(X_train, "columns") else [],
            "preprocessors": preprocessors,
            "algorithm": algorithm_name,
            "X_test": X_test,
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, algorithm_name)
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_gradient_boosting(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Gradient Boosting requires train/test data")
        effective = self._effective_params(instance, inputs)
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        if not problem_type:
             problem_type = "classification"

        n_estimators = int(effective.get("n_estimators", "100"))
        learning_rate = float(effective.get("learning_rate", "0.1"))
        max_depth = int(effective.get("max_depth", "3"))
        random_state = int(effective.get("random_state", 42))
        
        if problem_type == "regression":
            model = GradientBoostingRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state,
            )
        else:
            model = GradientBoostingClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state,
            )
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        model_payload = {
            "estimator": model,
            "X_test": X_test,  # Store test features for graph generation
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": list(X_train.columns) if hasattr(X_train, "columns") else [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "GradientBoosting",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "GradientBoosting")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_adaboost(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("AdaBoost requires train/test data")
        effective = self._effective_params(instance, inputs)
        n_estimators = int(effective.get("n_estimators", "50"))
        learning_rate = float(effective.get("learning_rate", "1.0"))
        random_state = int(effective.get("random_state", 42))
        
        model = AdaBoostClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=random_state)
        model.fit(train_payload["X"], train_payload["y"])
        predictions = model.predict(test_payload["X"])
        
        model_payload = {
            "estimator": model,
            "X_test": test_payload["X"],  # Store test features for graph generation
            "y_true": test_payload["y"],
            "y_pred": predictions,
            "problem_type": "classification",
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns") or [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "AdaBoost",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "AdaBoost")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_knn(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("KNN requires train/test data")
        effective = self._effective_params(instance, inputs)
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        n_neighbors = int(effective.get("n_neighbors", "5"))
        weights = effective.get("weights", "uniform")
        
        # Use GPU if available and requested
        if self.device == "gpu" and CUML_IMPORTED and cuml is not None:
            from cuml.neighbors import KNeighborsClassifier as cuKNeighborsClassifier  # type: ignore[import-untyped]
            from cuml.neighbors import KNeighborsRegressor as cuKNeighborsRegressor  # type: ignore[import-untyped]
            X_train = self._convert_to_gpu(train_payload["X"])
            y_train = self._convert_to_gpu(train_payload["y"])
            X_test = self._convert_to_gpu(test_payload["X"])
            
            if problem_type == "regression":
                model = cuKNeighborsRegressor(n_neighbors=n_neighbors, weights=weights)
            else:
                model = cuKNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
            
            model.fit(X_train, y_train)
            predictions_gpu = model.predict(X_test)
            predictions = self._convert_to_cpu(predictions_gpu)
        else:
            if problem_type == "regression":
                model = KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights)
            else:
                model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
            
            model.fit(train_payload["X"], train_payload["y"])
            predictions = model.predict(test_payload["X"])
        
        model_payload = {
            "estimator": model,
            "X_test": test_payload["X"],  # Store test features for graph generation
            "y_true": test_payload["y"],
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns") or [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "KNN",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "KNN")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_naive_bayes(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Naive Bayes requires train/test data")
        effective = self._effective_params(instance, inputs)
        alpha = float(effective.get("alpha", "1.0"))
        
        model = GaussianNB(var_smoothing=alpha)
        model.fit(train_payload["X"], train_payload["y"])
        predictions = model.predict(test_payload["X"])
        
        model_payload = {
            "estimator": model,
            "X_test": test_payload["X"],  # Store test features for graph generation
            "y_true": test_payload["y"],
            "y_pred": predictions,
            "problem_type": "classification",
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns") or [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "NaiveBayes",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "NaiveBayes")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_neural_network(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Neural Network node with optimized training."""
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        import time
        
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Neural Network requires train/test data")
        
        # Use _prepare_model_data to handle target selection and encoding (like other ML nodes)
        X_train, y_train, problem_type_from_data, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        # Check for missing values - Neural Networks cannot handle NaN
        if isinstance(X_train, pd.DataFrame):
            missing_cols = X_train.columns[X_train.isna().any()].tolist()
            if missing_cols:
                raise ValueError(
                    f"Data contains missing values (NaN) in {len(missing_cols)} column(s): "
                    f"{missing_cols[:5]}{'...' if len(missing_cols) > 5 else ''}. "
                    f"Neural Networks cannot train on data with missing values.\n\n"
                    f"💡 Suggested fix: Add a 'Data Cleaner' node before Train/Test Split to handle missing values. "
                    f"The Data Cleaner can fill missing values with mean, median, mode, or drop rows with NaN."
                )
        elif hasattr(X_train, 'isna'):
            if X_train.isna().any():
                raise ValueError(
                    f"Training data contains missing values (NaN). "
                    f"Neural Networks cannot train on data with missing values.\n\n"
                    f"💡 Suggested fix: Add a 'Data Cleaner' node before Train/Test Split to handle missing values."
                )
        
        # Also check target for missing values
        if y_train is not None and hasattr(y_train, 'isna') and y_train.isna().any():
            n_missing = y_train.isna().sum()
            raise ValueError(
                f"Target column '{target_col}' contains {n_missing} missing value(s). "
                f"Cannot train with missing target values.\n\n"
                f"💡 Suggested fix: Add a 'Data Cleaner' node before Train/Test Split to drop rows with missing target values."
            )
        
        # Get parameters - use problem_type from node properties first, then from data
        problem_type = instance.properties.get("problem_type", problem_type_from_data or "classification")
        layer1 = int(instance.properties.get("layer1_neurons", "64"))
        
        # Force single hidden layer as per new UI design
        hidden_layer_sizes = (layer1,)
        num_layers = 1

        activation = instance.properties.get("activation", "relu")
        epochs = int(instance.properties.get("epochs", "100"))
        batch_size = int(instance.properties.get("batch_size", "32"))
        learning_rate = float(instance.properties.get("learning_rate", "0.001"))
        optimizer = instance.properties.get("optimizer", "adam")
        random_state = int(instance.properties.get("random_state", "42"))
        
        # Map activation functions
        activation_map = {
            "relu": "relu",
            "tanh": "tanh", 
            "sigmoid": "logistic",
            "leaky_relu": "relu"  # sklearn doesn't have leaky_relu, use relu
        }
        sklearn_activation = activation_map.get(activation, "relu")
        
        # Map optimizer
        solver_map = {
            "adam": "adam",
            "sgd": "sgd",
            "rmsprop": "adam",  # sklearn doesn't have rmsprop
            "adagrad": "sgd"   # sklearn doesn't have adagrad
        }
        solver = solver_map.get(optimizer, "adam")
        
        # Optimize batch size - ensure it's reasonable
        n_samples = len(X_train)
        optimal_batch_size = min(batch_size, max(32, n_samples // 10))  # At least 10 batches
        
        # Enable early stopping for better performance and to prevent overfitting
        # Use validation_fraction for internal validation
        validation_fraction = 0.1  # Use 10% for validation
        n_iter_no_change = max(10, epochs // 10)  # Stop if no improvement for 10% of epochs
        
        # Create model based on problem type with optimized settings
        if problem_type == "regression":
            model = MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                activation=sklearn_activation,
                solver=solver,
                learning_rate_init=learning_rate,
                max_iter=epochs,
                batch_size=optimal_batch_size,
                random_state=random_state,
                early_stopping=True,
                validation_fraction=validation_fraction,
                n_iter_no_change=n_iter_no_change,
                tol=1e-4,  # Tolerance for early stopping
                verbose=False,
                warm_start=False  # Disable warm_start for cleaner training
            )
        else:
            model = MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation=sklearn_activation,
                solver=solver,
                learning_rate_init=learning_rate,
                max_iter=epochs,
                batch_size=optimal_batch_size,
                random_state=random_state,
                early_stopping=True,
                validation_fraction=validation_fraction,
                n_iter_no_change=n_iter_no_change,
                tol=1e-4,  # Tolerance for early stopping
                verbose=False,
                warm_start=False  # Disable warm_start for cleaner training
            )
        
        # Estimate training time based on dataset size and epochs
        # Rough heuristic: ~0.001-0.01 seconds per sample per epoch for MLP
        estimated_time = n_samples * epochs * 0.0005 / optimal_batch_size
        estimated_time = max(1, min(estimated_time, 600))  # Clamp between 1s and 10min
        
        # Emit training start signal with estimated time
        if hasattr(self, '_nn_training_callback') and self._nn_training_callback:
            try:
                self._nn_training_callback("start", {
                    "total_epochs": epochs, 
                    "node_id": instance.node_id,
                    "estimated_time": estimated_time
                })
                # Also emit initial progress with ETA
                self._nn_training_callback("progress", {
                    "epoch": 0,
                    "total_epochs": epochs,
                    "eta": estimated_time,
                    "node_id": instance.node_id
                })
            except Exception:
                pass  # Ignore callback errors to prevent crashes
        
        # Train the model using sklearn's optimized fit() method
        # This is much more efficient than manual epoch loops and prevents crashes
        start_time = time.time()
        try:
            model.fit(X_train, y_train)
        except Exception as e:
            # If training fails due to convergence, try with reduced complexity
            error_str = str(e).lower()
            if "convergence" in error_str or "did not converge" in error_str:
                # Reduce max_iter and disable early stopping as fallback
                model.max_iter = min(epochs, 50)
                model.early_stopping = False
                model.fit(X_train, y_train)
            else:
                raise
        
        training_time = time.time() - start_time
        
        # Get final metrics efficiently
        final_loss = float(model.loss_) if hasattr(model, 'loss_') else 0.0
        final_score = float(model.score(X_train, y_train))
        n_iter_actual = int(model.n_iter_) if hasattr(model, 'n_iter_') else epochs
        
        # Make predictions
        predictions = model.predict(X_test)
        
        # Build optimized training history (only store summary, not every epoch)
        # This prevents memory issues from storing thousands of epoch values
        # Guard against None values for best_loss_ to avoid float(None) errors
        validation_score: Optional[float] = None
        if hasattr(model, "best_loss_"):
            best_loss = getattr(model, "best_loss_", None)
            if isinstance(best_loss, (int, float)):
                validation_score = float(best_loss)
        
        training_history = {
            "final_loss": final_loss,
            "final_accuracy": final_score,
            "n_iter": n_iter_actual,
            "converged": model.n_iter_ < epochs if hasattr(model, 'n_iter_') else True,
            "training_time_seconds": training_time,
            "validation_score": validation_score,
        }
        
        # Emit training complete with final metrics
        if hasattr(self, '_nn_training_callback') and self._nn_training_callback:
            try:
                # Update progress dialog with final values
                self._nn_training_callback("progress", {
                    "epoch": n_iter_actual,
                    "total_epochs": epochs,
                    "loss": final_loss,
                    "accuracy": final_score,
                    "eta": 0,
                    "node_id": instance.node_id
                })
                self._nn_training_callback("complete", {"node_id": instance.node_id})
            except Exception:
                pass  # Ignore callback errors to prevent crashes
        
        # Build model payload
        model_payload = {
            "estimator": model,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns") or [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": f"NeuralNetwork_{num_layers}L",
            "training_history": training_history,
            "architecture": {
                "layers": num_layers,
                "neurons": hidden_layer_sizes,
                "activation": activation,
                "optimizer": optimizer
            }
        }
        
        self._save_model_if_requested(instance, model_payload, f"NeuralNetwork_{num_layers}L")
        
        return NodeExecutionResult(outputs={
            "model": model_payload,
            "training_history": training_history
        })

    def _exec_kmeans(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("K-Means requires train/test data")
        
        n_clusters = int(instance.properties.get("n_clusters", "3"))
        random_state = int(instance.properties.get("random_state", 42))
        max_iter = int(instance.properties.get("max_iter", "300"))
        
        # Use GPU if available and requested
        if self.device == "gpu" and CUML_IMPORTED and cuml is not None:
            from cuml.cluster import KMeans as cuKMeans  # type: ignore[import-untyped]
            X_train = self._convert_to_gpu(train_payload["X"])
            X_test = self._convert_to_gpu(test_payload["X"])
            
            model = cuKMeans(n_clusters=n_clusters, random_state=random_state, max_iter=max_iter, n_init=10)
            model.fit(X_train)
            predictions_gpu = model.predict(X_test)
            predictions = self._convert_to_cpu(predictions_gpu)
        else:
            model = KMeans(n_clusters=n_clusters, random_state=random_state, max_iter=max_iter, n_init=10)
            model.fit(train_payload["X"])
            predictions = model.predict(test_payload["X"])
        
        # For clustering, we don't have y_true in the traditional sense
        # We'll use the predictions as the output
        model_payload = {
            "estimator": model,
            "y_pred": predictions,
            "y_true": predictions,  # For clustering, predictions are the labels
            "problem_type": "clustering",
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns") or [],
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": "KMeans",
            "test_X": test_payload["X"],  # Store test X for silhouette score calculation
        }
        self._save_model_if_requested(instance, model_payload, "KMeans")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _parse_layers_spec(self, raw_value: Any) -> List[int]:
        if raw_value is None:
            return [3, 5, 2]
        try:
            if isinstance(raw_value, str):
                raw = raw_value.strip()
                if raw.startswith("["):
                    data = json.loads(raw)
                else:
                    data = raw
            else:
                data = raw_value
            if isinstance(data, list):
                layers: List[int] = []
                for item in data:
                    if isinstance(item, int):
                        layers.append(item)
                    elif isinstance(item, dict):
                        for key in ("units", "neurons", "count"):
                            if key in item and isinstance(item[key], int):
                                layers.append(item[key])
                                break
                return layers if layers else [3, 5, 2]
            if isinstance(data, str):
                parts = [p.strip() for p in data.split(",") if p.strip()]
                layers = []
                for part in parts:
                    try:
                        layers.append(int(part))
                    except ValueError:
                        continue
                return layers if layers else [3, 5, 2]
        except Exception:
            pass
        return [3, 5, 2]

    def _exec_dl_architecture(self, instance: NodeInstance) -> NodeExecutionResult:
        num_hidden = int(instance.properties.get("num_hidden_layers", "1") or 1)
        # Defaults matching schema: 32, 16, 8, 8, 8
        defaults = [32, 16, 8, 8, 8]
        hidden_layers: List[int] = []
        for idx in range(1, max(1, num_hidden) + 1):
            key = f"layer{idx}_neurons"
            default_val = defaults[idx - 1] if idx <= len(defaults) else 8
            hidden_layers.append(int(instance.properties.get(key, str(default_val)) or default_val))
        if not hidden_layers:
            hidden_layers = self._parse_layers_spec(instance.properties.get("layers"))
        # DL extension contract: type, output_semantics, supports_mask (see docs/DL_NODE_CONTRACT.md)
        return NodeExecutionResult(
            outputs={
                "architecture": {
                    "type": "mlp",
                    "output_semantics": "flat",
                    "supports_mask": False,
                    "hidden_layers": hidden_layers,
                    "layers": hidden_layers,
                }
            }
        )

    def _exec_dl_cnn_architecture(self, instance: NodeInstance) -> NodeExecutionResult:
        """Output architecture spec with type=cnn, conv_blocks, fc_layers (see docs/CNN_ARCHITECTURE_AND_IMAGE_DATA.md)."""
        num_blocks = int(instance.properties.get("num_conv_blocks", "3") or 3)
        num_blocks = max(1, min(6, num_blocks))
        conv_blocks: List[Dict[str, int]] = []
        for i in range(1, num_blocks + 1):
            ch = int(instance.properties.get(f"block{i}_channels", "32") or 32)
            k = int(instance.properties.get(f"block{i}_kernel", "3") or 3)
            p = int(instance.properties.get(f"block{i}_pool", "2") or 2)
            conv_blocks.append({"out_channels": ch, "kernel_size": k, "pool_size": p})
        num_fc = int(instance.properties.get("num_fc_layers", "2") or 2)
        num_fc = max(0, min(4, num_fc))
        fc_layers: List[int] = []
        for i in range(1, num_fc + 1):
            n = int(instance.properties.get(f"fc{i}_neurons", "128") or 128)
            fc_layers.append(n)
        return NodeExecutionResult(
            outputs={
                "architecture": {
                    "type": "cnn",
                    "output_semantics": "flat",
                    "supports_mask": False,
                    "input_semantics": "spatial",
                    "conv_blocks": conv_blocks,
                    "fc_layers": fc_layers,
                }
            }
        )

    def _exec_image_dataset(self, instance: NodeInstance) -> NodeExecutionResult:
        """Load image paths and labels from folder (class per subdir) or CSV; output dataframe payload with image_mode metadata."""
        import os
        source = (instance.properties.get("source") or "folder").strip().lower()
        image_height = int(instance.properties.get("image_height", "64") or 64)
        image_width = int(instance.properties.get("image_width", "64") or 64)
        channels = int(instance.properties.get("channels", "3") or 3)
        paths: List[str] = []
        labels: List[str] = []
        if source == "csv":
            csv_path = (instance.properties.get("csv_path") or "").strip()
            path_col = (instance.properties.get("path_column") or "path").strip()
            label_col = (instance.properties.get("label_column") or "label").strip()
            if not csv_path or not os.path.isfile(csv_path):
                raise ValueError("Image Dataset (CSV): CSV Path must point to an existing file")
            df_csv = pd.read_csv(csv_path)
            if path_col not in df_csv.columns:
                raise ValueError(f"Image Dataset (CSV): Path column '{path_col}' not found. Columns: {list(df_csv.columns)}")
            if label_col not in df_csv.columns:
                raise ValueError(f"Image Dataset (CSV): Label column '{label_col}' not found. Columns: {list(df_csv.columns)}")
            for _, row in df_csv.iterrows():
                p = str(row[path_col]).strip()
                if p and os.path.isfile(p):
                    paths.append(os.path.abspath(p))
                    labels.append(str(row[label_col]))
        else:
            folder_path = (instance.properties.get("folder_path") or "").strip()
            if not folder_path or not os.path.isdir(folder_path):
                raise ValueError("Image Dataset (Folder): Folder Path must be an existing directory")
            root = os.path.abspath(folder_path)
            exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
            for class_name in sorted(os.listdir(root)):
                subdir = os.path.join(root, class_name)
                if not os.path.isdir(subdir):
                    continue
                for fname in os.listdir(subdir):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in exts:
                        continue
                    paths.append(os.path.join(subdir, fname))
                    labels.append(class_name)
        if not paths:
            raise ValueError("Image Dataset: No images found. Check folder path or CSV path/label columns.")
        df = pd.DataFrame({"path": paths, "label": labels})
        num_classes = int(len(pd.Series(labels).unique()))
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": "label",
                    "problem_type": "classification",
                    "image_mode": True,
                    "image_size": (image_height, image_width),
                    "channels": channels,
                    "num_classes": num_classes,
                    "raw_schema": [{"name": "path", "kind": "categorical", "dtype": "str"}, {"name": "label", "kind": "categorical", "dtype": "str"}],
                    "preprocessors": [],
                }
            }
        )

    def _exec_dl_activation_config(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        if train_payload is None:
            raise ValueError("Activation Config requires training dataset input")

        # Get the dataframe to validate
        df_or_X = train_payload.get("X") if "X" in train_payload else train_payload.get("data")
        
        arch = inputs.get("architecture") or {}
        arch_type = (arch.get("type") or "mlp").strip().lower() or "mlp"
        if arch_type not in ("mlp", "cnn"):
            raise ValueError(
                f"Activation Config supports 'mlp' and 'cnn' only. Got '{arch.get('type')}'."
            )

        # Early validation: Check for non-numeric columns (MLP requires all numeric; CNN uses image paths)
        if arch_type == "mlp" and hasattr(df_or_X, 'select_dtypes'):
            object_cols = df_or_X.select_dtypes(include=['object', 'category']).columns.tolist()
            target_cols_raw = instance.properties.get("target_columns", "[]")
            target_col = (instance.properties.get("target_column") or "").strip()
            try:
                target_cols = json.loads(target_cols_raw) if isinstance(target_cols_raw, str) else target_cols_raw
            except Exception:
                target_cols = []
            if target_col and target_col not in target_cols:
                target_cols.append(target_col)
            non_target_object_cols = [c for c in object_cols if c not in target_cols]
            if non_target_object_cols:
                raise ValueError(
                    f"Deep Learning (MLP) requires all features to be numeric. "
                    f"Non-numeric columns: {non_target_object_cols}. "
                    f"Use 'Categorical Feature Encoding' or 'Drop Columns'."
                )

        # CNN path: require image data (path column or image_mode payload)
        if arch_type == "cnn":
            return self._exec_dl_activation_config_cnn(instance, inputs, arch, train_payload)

        hidden_layers = arch.get("hidden_layers") or self._parse_layers_spec(arch.get("layers"))
        if not hidden_layers:
            hidden_layers = [32]  # Default matching schema

        target_type = instance.properties.get("target_type", "binary_classification")
        target_column = (instance.properties.get("target_column") or "").strip()
        target_columns_raw = instance.properties.get("target_columns", "[]")
        try:
            target_columns = json.loads(target_columns_raw) if isinstance(target_columns_raw, str) else target_columns_raw
        except Exception:
            target_columns = []
        if target_columns and not isinstance(target_columns, list):
            target_columns = []

        if target_columns:
            targets = [str(col) for col in target_columns if str(col).strip()]
        elif target_column:
            targets = [target_column]
        else:
            raise ValueError("Activation Config requires a target column selection")

        if target_type == "multilabel_classification" and len(targets) < 1:
            raise ValueError("Multi-label classification requires at least one target column")
        if target_type in ("binary_classification", "multiclass_classification") and len(targets) != 1:
            raise ValueError("Binary/Multi-class classification requires exactly one target column")
        if target_type == "regression" and len(targets) < 1:
            raise ValueError("Regression requires at least one target column")

        df_or_X = train_payload.get("X") if "X" in train_payload else train_payload.get("data")
        input_dim = 0
        if hasattr(df_or_X, "shape"):
            try:
                if hasattr(df_or_X, "columns") and targets:
                    input_dim = int(df_or_X.drop(columns=targets, errors="ignore").shape[1])
                else:
                    input_dim = int(df_or_X.shape[1])
            except Exception:
                input_dim = 0
        # Architecture/data compatibility: MLP requires positive input dimension from data
        if input_dim <= 0:
            raise ValueError(
                "Data has no feature columns or could not infer input dimension. "
                "Activation Config requires numeric features for MLP. "
                "Ensure the training input has at least one feature column and target columns are excluded from the feature set."
            )

        output_dim = 0
        output_activation = "linear"
        loss_function = "mse"
        problem_type = "classification"
        y_values = None
        if hasattr(df_or_X, "columns") and targets:
            try:
                y_values = df_or_X[targets[0]] if len(targets) == 1 else df_or_X[targets]
            except Exception:
                y_values = None
        if y_values is None and train_payload.get("y") is not None:
            y_values = train_payload["y"]

        if target_type == "regression":
            problem_type = "regression"
            output_activation = "linear"
            loss_function = "mse"
            output_dim = len(targets)
        elif target_type == "multiclass_classification":
            output_activation = "softmax"
            loss_function = "cross_entropy"
            if y_values is None:
                raise ValueError("Unable to infer class count for multi-class target")
            try:
                output_dim = int(len(np.unique(y_values)))
            except Exception:
                output_dim = 0
        elif target_type == "multilabel_classification":
            output_activation = "sigmoid"
            loss_function = "binary_crossentropy"
            output_dim = len(targets)
        else:
            output_activation = "sigmoid"
            loss_function = "binary_crossentropy"
            output_dim = 1

        overrides_raw = instance.properties.get("per_layer_overrides", "[]")
        try:
            overrides = json.loads(overrides_raw) if isinstance(overrides_raw, str) else overrides_raw
        except Exception:
            overrides = []

        # Prepare X_train and y_train for embedding in model_graph
        # These will flow through to Training Strategy
        X_train = None
        y_train = None
        payload_y = train_payload.get("y")
        if payload_y is not None:
            # Train/Test Split (or similar) already provides "X" (features) and "y" (target).
            # Use them directly. Otherwise we'd extract from "X" (which has no target) and get y_train=None -> scalar.
            X_train = train_payload.get("X") if "X" in train_payload else train_payload.get("data")
            y_train = payload_y
        elif hasattr(df_or_X, "columns") and targets:
            try:
                y_train = df_or_X[targets[0]] if len(targets) == 1 else df_or_X[targets]
                X_train = df_or_X.drop(columns=targets, errors="ignore")
            except Exception:
                X_train = df_or_X
                y_train = None
        else:
            X_train = df_or_X

        return NodeExecutionResult(
            outputs={
                "model_graph": {
                    "hidden_layers": hidden_layers,
                    "input_dim": input_dim,
                    "output_dim": output_dim,
                    "target_type": target_type,
                    "problem_type": problem_type,
                    "target_columns": targets,
                    "target_column": targets[0] if targets else "",
                    "activation": instance.properties.get("activation", "relu"),
                    "per_layer_overrides": overrides or [],
                    "output_activation": output_activation,
                    "loss_function": loss_function,
                    # Embed train data for flow to Training Strategy
                    "X_train": X_train,
                    "y_train": y_train,
                    "dataset_id": train_payload.get("dataset_id"),
                    "dataset_name": train_payload.get("dataset_name"),
                }
            }
        )

    def _exec_dl_activation_config_cnn(
        self, instance: NodeInstance, inputs: Dict[str, Any], arch: Dict[str, Any], train_payload: Dict[str, Any]
    ) -> NodeExecutionResult:
        """Build model_graph for CNN: image paths or in-memory flattened images (e.g. MNIST) + labels, input_shape, conv_blocks, fc_layers."""
        df_or_X = train_payload.get("X") if "X" in train_payload else train_payload.get("data")
        path_col = None
        if hasattr(df_or_X, "columns"):
            for c in ("path", "image_path"):
                if c in df_or_X.columns:
                    path_col = c
                    break
        image_mode = train_payload.get("image_mode") is True
        if not image_mode and path_col is None:
            raise ValueError(
                "CNN Activation Config requires image data: connect 'Image Dataset' -> 'Train/Test Split' -> this node, "
                "or use Preloaded Dataset (DL) with MNIST (image_mode is set automatically)."
            )
        image_size = train_payload.get("image_size", (64, 64))
        if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
            h, w = int(image_size[0]), int(image_size[1])
        else:
            h, w = 64, 64
        channels = int(train_payload.get("channels", 3) or 3)
        input_shape = (channels, h, w)

        target_type = instance.properties.get("target_type", "multiclass_classification")
        target_column = (instance.properties.get("target_column") or "target").strip()
        target_columns_raw = instance.properties.get("target_columns", "[]")
        try:
            target_columns = json.loads(target_columns_raw) if isinstance(target_columns_raw, str) else target_columns_raw
        except Exception:
            target_columns = []
        if not target_columns and target_column:
            target_columns = [target_column]
        if not target_columns:
            target_columns = ["label"]
        targets = [str(c) for c in target_columns if str(c).strip()]

        y_train = train_payload.get("y")
        if y_train is None and hasattr(df_or_X, "columns"):
            try:
                y_train = df_or_X[targets[0]] if len(targets) == 1 else df_or_X[targets].values
            except Exception:
                y_train = None
        if y_train is None:
            raise ValueError("CNN Activation Config: could not get labels from train payload (need 'y' or target column).")

        num_classes = train_payload.get("num_classes")
        if num_classes is not None:
            output_dim = int(num_classes)
        else:
            try:
                output_dim = int(len(np.unique(np.asarray(y_train))))
            except Exception:
                output_dim = 2
        output_dim = max(1, output_dim)
        output_activation = "softmax" if output_dim > 1 else "sigmoid"
        loss_function = "cross_entropy" if output_dim > 1 else "binary_crossentropy"

        image_paths_train = []
        X_train_images = None
        if path_col and hasattr(df_or_X, "__getitem__"):
            image_paths_train = df_or_X[path_col].astype(str).tolist()
        elif image_mode and path_col is None:
            # In-memory flattened images (e.g. built-in MNIST: 784 = 28*28*1)
            expected_flat = h * w * channels
            if hasattr(df_or_X, "columns"):
                feature_cols = [c for c in df_or_X.columns if c not in targets]
                X_flat = df_or_X[feature_cols].to_numpy(dtype=np.float32) if hasattr(df_or_X, "to_numpy") else np.array(df_or_X[feature_cols], dtype=np.float32)
            else:
                X_flat = np.asarray(df_or_X, dtype=np.float32)
            if X_flat.ndim == 2 and X_flat.shape[1] == expected_flat:
                # Reshape (N, H*W*C) -> (N, H, W, C), then training will use (N, C, H, W)
                X_train_images = X_flat.reshape(-1, h, w, channels)
                # Normalize to [0,1] like path-based loader
                if X_train_images.max() > 1.0:
                    X_train_images = X_train_images / 255.0
            if X_train_images is None:
                raise ValueError(
                    f"CNN with image_mode and no path column expects flattened pixel data of size {expected_flat} "
                    f"(image_size={h}x{w}, channels={channels}). Got shape {getattr(X_flat, 'shape', '?')}. "
                    "Use Preloaded Dataset (DL) with MNIST or Image Dataset with path column."
                )

        path_col = path_col or "path"
        if not image_paths_train and X_train_images is None:
            image_paths_train = []

        conv_blocks = arch.get("conv_blocks") or [{"out_channels": 32, "kernel_size": 3, "pool_size": 2}]
        fc_layers = arch.get("fc_layers") or [128, 64]

        out = {
            "type": "cnn",
            "input_shape": input_shape,
            "conv_blocks": conv_blocks,
            "fc_layers": fc_layers,
            "output_dim": output_dim,
            "problem_type": "classification",
            "target_type": target_type,
            "target_columns": targets,
            "target_column": targets[0] if targets else "label",
            "output_activation": output_activation,
            "loss_function": loss_function,
            "image_paths_train": image_paths_train if image_paths_train else [],
            "y_train": y_train,
            "image_size": (h, w),
            "channels": channels,
            "dataset_id": train_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name"),
        }
        if X_train_images is not None:
            out["X_train_images"] = X_train_images
        return NodeExecutionResult(outputs={"model_graph": out})

    def _exec_dl_init_regularization_cnn(
        self, instance: NodeInstance, inputs: Dict[str, Any], model_graph: Dict[str, Any]
    ) -> NodeExecutionResult:
        """Build PyTorch CNN from model_graph (input_shape, conv_blocks, fc_layers, output_dim)."""
        try:
            import torch.nn as nn
        except Exception as exc:  # noqa: BLE001
            raise ValueError("PyTorch is required for DL execution. Please install torch.") from exc

        input_shape = model_graph.get("input_shape", (3, 64, 64))
        if isinstance(input_shape, (list, tuple)) and len(input_shape) >= 3:
            in_c, in_h, in_w = int(input_shape[0]), int(input_shape[1]), int(input_shape[2])
        else:
            in_c, in_h, in_w = 3, 64, 64
        conv_blocks = model_graph.get("conv_blocks") or [{"out_channels": 32, "kernel_size": 3, "pool_size": 2}]
        fc_layers = model_graph.get("fc_layers") or [128, 64]
        output_dim = int(model_graph.get("output_dim", 2) or 2)

        init_reg = {
            "initializer": instance.properties.get("initializer", "xavier"),
            "dropout_rate": float(instance.properties.get("dropout_rate", "0.0") or 0.0),
            "batch_norm": (instance.properties.get("batch_norm", "false") == "true"),
            "l1": float(instance.properties.get("l1", "0.0") or 0.0),
            "l2": float(instance.properties.get("l2", "0.0") or 0.0),
        }
        dropout_rate = float(init_reg.get("dropout_rate", 0.0) or 0.0)
        use_bn = bool(init_reg.get("batch_norm", False))

        modules: List[nn.Module] = []
        c, h, w = in_c, in_h, in_w
        for i, blk in enumerate(conv_blocks):
            out_ch = int(blk.get("out_channels", 32))
            k = int(blk.get("kernel_size", 3))
            pool = int(blk.get("pool_size", 2))
            modules.append(nn.Conv2d(c, out_ch, kernel_size=k, padding=k // 2))
            if use_bn:
                modules.append(nn.BatchNorm2d(out_ch))
            modules.append(nn.ReLU(inplace=True))
            if dropout_rate > 0:
                modules.append(nn.Dropout2d(dropout_rate))
            modules.append(nn.MaxPool2d(pool))
            c = out_ch
            h, w = max(1, h // pool), max(1, w // pool)

        modules.append(nn.Flatten())
        flat_dim = c * h * w
        for fc_size in fc_layers:
            fc_size = int(fc_size)
            modules.append(nn.Linear(flat_dim, fc_size))
            modules.append(nn.ReLU(inplace=True))
            if dropout_rate > 0:
                modules.append(nn.Dropout(dropout_rate))
            flat_dim = fc_size
        modules.append(nn.Linear(flat_dim, output_dim))

        model = nn.Sequential(*modules)
        initializer = (init_reg.get("initializer") or "xavier").lower()
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                if initializer == "he":
                    nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")
                elif initializer == "normal":
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                else:
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                    else:
                        nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        return NodeExecutionResult(
            outputs={
                "initialized_model": {
                    "model": model,
                    "model_graph": model_graph,
                    "init_regularization": init_reg,
                }
            }
        )

    def _exec_dl_init_regularization(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        try:
            import torch.nn as nn
        except Exception as exc:  # noqa: BLE001
            raise ValueError("PyTorch is required for DL execution. Please install torch.") from exc

        model_graph = inputs.get("model_graph") or {}
        arch_type = (model_graph.get("type") or "mlp").strip().lower()

        if arch_type == "cnn":
            return self._exec_dl_init_regularization_cnn(instance, inputs, model_graph)

        hidden_layers = self._parse_layers_spec(model_graph.get("hidden_layers") or model_graph.get("layers"))
        input_dim = int(model_graph.get("input_dim", 0) or 0)
        output_dim = int(model_graph.get("output_dim", 0) or 0)
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("Activation Config must infer valid input/output dimensions before initialization")

        activation_name = model_graph.get("activation", "relu")
        output_activation = model_graph.get("output_activation", "linear")
        loss_function = model_graph.get("loss_function", "mse")
        per_layer_overrides = model_graph.get("per_layer_overrides", [])
        override_map: Dict[int, str] = {}
        if isinstance(per_layer_overrides, list):
            for item in per_layer_overrides:
                if isinstance(item, dict):
                    idx = item.get("index") if "index" in item else item.get("layer")
                    if isinstance(idx, int) and "activation" in item:
                        override_map[idx] = str(item["activation"])

        def activation_for(idx: int) -> str:
            return override_map.get(idx, activation_name)

        def activation_module(name: str) -> nn.Module:
            name = (name or "relu").lower()
            if name == "tanh":
                return nn.Tanh()
            if name == "sigmoid":
                return nn.Sigmoid()
            if name == "linear":
                return nn.Identity()
            return nn.ReLU()

        init_reg = {
            "initializer": instance.properties.get("initializer", "xavier"),
            "dropout_rate": float(instance.properties.get("dropout_rate", "0.0") or 0.0),
            "batch_norm": (instance.properties.get("batch_norm", "false") == "true"),
            "l1": float(instance.properties.get("l1", "0.0") or 0.0),
            "l2": float(instance.properties.get("l2", "0.0") or 0.0),
        }
        dropout_rate = float(init_reg.get("dropout_rate", 0.0) or 0.0)
        batch_norm = bool(init_reg.get("batch_norm", False))

        layers_modules: List[nn.Module] = []
        prev_dim = input_dim
        for idx, size in enumerate(hidden_layers):
            layers_modules.append(nn.Linear(prev_dim, size))
            if batch_norm:
                layers_modules.append(nn.BatchNorm1d(size))
            layers_modules.append(activation_module(activation_for(idx)))
            if dropout_rate > 0:
                layers_modules.append(nn.Dropout(dropout_rate))
            prev_dim = size

        layers_modules.append(nn.Linear(prev_dim, output_dim))
        if (
            loss_function not in ("cross_entropy", "binary_crossentropy")
            and output_activation
            and output_activation != "linear"
        ):
                layers_modules.append(activation_module(output_activation))

        model = nn.Sequential(*layers_modules)

        initializer = (init_reg.get("initializer") or "xavier").lower()
        for m in model.modules():
            if isinstance(m, nn.Linear):
                if initializer == "he":
                    nn.init.kaiming_uniform_(m.weight)
                elif initializer == "normal":
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                else:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        return NodeExecutionResult(
            outputs={
                "initialized_model": {
                    "model": model,
                    "model_graph": model_graph,
                    "init_regularization": init_reg,
                }
            }
        )

    def _exec_dl_training_strategy(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
        except Exception as exc:  # noqa: BLE001
            raise ValueError("PyTorch is required for DL execution. Please install torch.") from exc
        
        # Core-only imports (must remain UI-agnostic)
        from .metric_bus import get_global_metric_bus
        from .metric_nodes import GradientNormMetricNode, TrainingLossMetricNode, ValidationLossMetricNode
        from .live_training import get_global_live_training_controller

        test_payload = inputs.get("test")
        if test_payload is None:
            raise ValueError("DL Training Strategy requires test data input")

        initialized_payload = inputs.get("initialized_model") or {}
        model = initialized_payload.get("model")
        model_graph = initialized_payload.get("model_graph") or {}
        init_reg = initialized_payload.get("init_regularization") or {}
        if model is None:
            raise ValueError("Training Strategy requires an initialized model")

        # Extract train data from model_graph (embedded by Activation Config)
        X_train = model_graph.get("X_train")
        y_train = model_graph.get("y_train")
        image_paths_train = model_graph.get("image_paths_train")
        X_train_images = model_graph.get("X_train_images")  # in-memory flattened CNN (e.g. MNIST)
        is_cnn_path = bool(
            (image_paths_train and isinstance(image_paths_train, (list, tuple)) and len(image_paths_train) > 0)
            or (X_train_images is not None)
        )
        if X_train is None and not is_cnn_path:
            raise ValueError("Training data not found in model spec. Ensure Activation Config is connected properly.")
        if is_cnn_path:
            y_train = model_graph.get("y_train")

        target_columns = model_graph.get("target_columns") or []
        target_column = model_graph.get("target_column") or ""
        target_col = target_columns if target_columns else target_column
        problem_type = model_graph.get("problem_type") or "classification"
        target_type = model_graph.get("target_type") or "binary_classification"

        # Prepare test data using the same target column(s)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)

        input_dim = int(model_graph.get("input_dim", 0) or 0)
        output_dim = int(model_graph.get("output_dim", 0) or 0)
        if not is_cnn_path and (input_dim <= 0 or output_dim <= 0):
            raise ValueError("Activation Config must infer valid input/output dimensions before training")
        if is_cnn_path and output_dim <= 0:
            output_dim = int(model_graph.get("output_dim", 2) or 2)

        cm = get_global_config_manager()
        power = (cm.get_power_profile() or "default") if cm else "default"
        cuda_available = torch.cuda.is_available()
        gpu_name = ""
        if cuda_available:
            try:
                gpu_name = (torch.cuda.get_device_name(0) or "").strip() or "CUDA"
            except Exception:
                gpu_name = "CUDA"

        if power == "minimum":
            device_choice = "cpu"
        elif power == "maximum":
            device_choice = "gpu" if cuda_available else "cpu"
        else:
            use_app_gpu = (
                cm is not None
                and cm.get_use_gpu()
                and cm.get_gpu_detected()
                and cuda_available
            )
            device_choice = "gpu" if use_app_gpu else (instance.properties.get("device", "cpu") or "cpu").lower()
        device = torch.device("cuda" if device_choice == "gpu" and cuda_available else "cpu")
        model.to(device)

        cpu_count = max(1, (os.cpu_count() or 4))
        _prev_priority = None
        if power == "minimum":
            num_workers = 0
            pin_memory = False
            torch_threads = 1
            try:
                import psutil
                _prev_priority = psutil.Process().nice()
                psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
            except Exception:
                pass
        elif power == "maximum":
            nw = 8 if device.type == "cuda" else min(4, cpu_count)
            num_workers = 0 if sys.platform == "win32" else nw
            pin_memory = device.type == "cuda"
            torch_threads = cpu_count
            try:
                import psutil
                _prev_priority = psutil.Process().nice()
                psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
            except Exception:
                pass
        else:
            nw = 4 if device.type == "cuda" else min(2, cpu_count)
            num_workers = 0 if sys.platform == "win32" else nw
            pin_memory = device.type == "cuda"
            torch_threads = max(1, cpu_count // 2)

        try:
            torch.set_num_threads(torch_threads)
        except Exception:
            pass

        lr = float(instance.properties.get("learning_rate", "0.001") or 0.001)
        optimizer_name = instance.properties.get("optimizer", "adam").lower()
        weight_decay = float(init_reg.get("l2", 0.0) or 0.0)
        def _build_optimizer(name: str, lr_val: float, wd_val: float, cfg) -> Any:
            name_l = (name or "adam").lower()
            if name_l == "sgd":
                momentum = cfg.momentum if (cfg and cfg.momentum is not None) else 0.0
                return optim.SGD(model.parameters(), lr=lr_val, momentum=float(momentum), weight_decay=wd_val)
            if name_l == "rmsprop":
                momentum = cfg.momentum if (cfg and cfg.momentum is not None) else 0.0
                eps = cfg.eps if (cfg and cfg.eps is not None) else 1e-8
                return optim.RMSprop(model.parameters(), lr=lr_val, momentum=float(momentum), eps=float(eps), weight_decay=wd_val)
            if name_l == "adamw":
                betas = cfg.betas if (cfg and cfg.betas is not None) else (0.9, 0.999)
                eps = cfg.eps if (cfg and cfg.eps is not None) else 1e-8
                return optim.AdamW(model.parameters(), lr=lr_val, betas=betas, eps=float(eps), weight_decay=wd_val)
            # default adam
            betas = cfg.betas if (cfg and cfg.betas is not None) else (0.9, 0.999)
            eps = cfg.eps if (cfg and cfg.eps is not None) else 1e-8
            return optim.Adam(model.parameters(), lr=lr_val, betas=betas, eps=float(eps), weight_decay=wd_val)

        live_ctl = get_global_live_training_controller()
        live_cfg = live_ctl.snapshot()
        optimizer = _build_optimizer(optimizer_name, lr, weight_decay, live_cfg if live_cfg.enabled else None)
        current_optimizer_name = optimizer_name
        current_wd = weight_decay
        current_lr = lr

        # Optional LR scheduler (kept lightweight; can be configured live)
        def _build_scheduler(opt, cfg) -> Any:
            sched = (cfg.lr_schedule if cfg and cfg.lr_schedule is not None else "none") if cfg else "none"
            sched = (sched or "none").lower()
            if sched == "step":
                step_size = int(cfg.step_size if cfg and cfg.step_size is not None else 10)
                gamma = float(cfg.gamma if cfg and cfg.gamma is not None else 0.1)
                return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, step_size), gamma=gamma)
            if sched == "exponential":
                gamma = float(cfg.gamma if cfg and cfg.gamma is not None else 0.99)
                return torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
            return None

        scheduler = _build_scheduler(optimizer, live_cfg if live_cfg.enabled else None)
        current_sched_type = (live_cfg.lr_schedule or "none").lower() if live_cfg.enabled else "none"
        current_sched_step_size = live_cfg.step_size if live_cfg.enabled else None
        current_sched_gamma = live_cfg.gamma if live_cfg.enabled else None

        loss_name = (model_graph.get("loss_function") or "mse").lower()
        if loss_name == "cross_entropy":
            criterion = nn.CrossEntropyLoss()
        elif loss_name == "binary_crossentropy":
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.MSELoss()

        # CNN path: build path-based or in-memory Dataset and DataLoader; encode labels
        if is_cnn_path:
            image_size = model_graph.get("image_size", (64, 64))
            if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
                img_h, img_w = int(image_size[0]), int(image_size[1])
            else:
                img_h, img_w = 64, 64
            channels = int(model_graph.get("channels", 3) or 3)
            y_train_np = np.array(y_train).ravel() if not hasattr(y_train, "to_numpy") else np.array(y_train).ravel()
            y_test_np = y_test.to_numpy().ravel() if hasattr(y_test, "to_numpy") else np.array(y_test).ravel()
            if problem_type == "classification" and not np.issubdtype(y_train_np.dtype, np.number):
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y_train_np = le.fit_transform(y_train_np)
                y_test_np = le.transform(y_test_np)
            batch_size = int(instance.properties.get("batch_size", "32") or 32)

            if X_train_images is not None:
                # In-memory CNN (e.g. built-in MNIST): X_train_images is (N, H, W, C) float32 [0,1]
                # PyTorch expects (N, C, H, W)
                X_tr = torch.from_numpy(np.ascontiguousarray(X_train_images)).permute(0, 3, 1, 2)
                y_tr = torch.tensor(y_train_np, dtype=torch.long if output_dim > 1 else torch.float32)
                train_ds = torch.utils.data.TensorDataset(X_tr, y_tr)
                loader = torch.utils.data.DataLoader(
                    train_ds, batch_size=max(1, batch_size), shuffle=True,
                    num_workers=num_workers, pin_memory=pin_memory,
                )
                def _build_loader(bs: int) -> Any:
                    return torch.utils.data.DataLoader(
                        train_ds, batch_size=max(1, int(bs)), shuffle=True,
                        num_workers=num_workers, pin_memory=pin_memory,
                    )
                # Build test set from test_payload (same flattened image format)
                X_test_images = None
                if test_payload.get("image_mode") is True and X_test is not None:
                    target_cols = target_col if isinstance(target_col, list) else [target_col]
                    if hasattr(X_test, "columns"):
                        feature_cols = [c for c in X_test.columns if c not in target_cols]
                        X_flat = np.array(X_test[feature_cols], dtype=np.float32)
                    else:
                        X_flat = np.asarray(X_test, dtype=np.float32)
                    expected_flat = img_h * img_w * channels
                    if X_flat.ndim == 2 and X_flat.shape[1] == expected_flat:
                        X_test_images = X_flat.reshape(-1, img_h, img_w, channels)
                        if X_test_images.max() > 1.0:
                            X_test_images = X_test_images / 255.0
                if X_test_images is not None:
                    X_te = torch.from_numpy(np.ascontiguousarray(X_test_images)).permute(0, 3, 1, 2)
                    y_te = torch.tensor(y_test_np, dtype=torch.long if output_dim > 1 else torch.float32)
                    test_ds = torch.utils.data.TensorDataset(X_te, y_te)
                    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=max(1, batch_size), shuffle=False)
                else:
                    test_loader = None
                X_test_tensor = None
                y_test_tensor = None
            else:
                try:
                    from PIL import Image
                except ImportError:
                    raise ValueError("CNN image loading requires Pillow. Install with: pip install Pillow")
                class _PathImageDataset(torch.utils.data.Dataset):
                    def __init__(self, paths: List[str], labels: np.ndarray, h: int, w: int, c: int):
                        self.paths = paths
                        self.labels = labels
                        self.h, self.w, self.c = h, w, c
                    def __len__(self):
                        return len(self.paths)
                    def __getitem__(self, i):
                        img = Image.open(self.paths[i]).convert("RGB" if self.c >= 3 else "L")
                        img = img.resize((self.w, self.h), getattr(Image, "Resampling", getattr(Image, "LANCZOS", Image.BICUBIC)))
                        arr = np.array(img)
                        if arr.ndim == 2:
                            arr = arr[:, :, np.newaxis]
                        if arr.shape[2] != self.c:
                            arr = arr[:, :, :self.c] if arr.shape[2] >= self.c else np.repeat(arr, self.c, axis=2)
                        arr = arr.astype(np.float32) / 255.0
                        t = torch.from_numpy(arr).permute(2, 0, 1)
                        return t, torch.tensor(self.labels[i], dtype=torch.long if output_dim > 1 else torch.float32)
                train_ds = _PathImageDataset(image_paths_train, y_train_np, img_h, img_w, channels)
                loader = torch.utils.data.DataLoader(
                    train_ds, batch_size=max(1, batch_size), shuffle=True,
                    num_workers=num_workers, pin_memory=pin_memory,
                )
                def _build_loader(bs: int) -> Any:
                    return torch.utils.data.DataLoader(
                        train_ds, batch_size=max(1, int(bs)), shuffle=True,
                        num_workers=num_workers, pin_memory=pin_memory,
                    )
                image_paths_test = None
                if hasattr(X_test, "columns") and ("path" in X_test.columns or "image_path" in X_test.columns):
                    path_col_test = "path" if "path" in X_test.columns else "image_path"
                    image_paths_test = X_test[path_col_test].astype(str).tolist()
                if image_paths_test:
                    test_ds = _PathImageDataset(image_paths_test, y_test_np, img_h, img_w, channels)
                    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=max(1, batch_size), shuffle=False)
                else:
                    test_loader = None
                X_test_tensor = None
                y_test_tensor = None
            current_batch_size = batch_size
        else:
            # Convert to numpy arrays (MLP / tensor path)
            X_train_np = X_train.to_numpy() if hasattr(X_train, "to_numpy") else np.array(X_train)
            X_test_np = X_test.to_numpy() if hasattr(X_test, "to_numpy") else np.array(X_test)
            y_train_np = y_train.to_numpy() if hasattr(y_train, "to_numpy") else np.array(y_train)
            y_test_np = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.array(y_test)

        # Ensure y_train / y_test are 1D (or 2D for multilabel). Reject scalars (shape ()) to avoid
        # "y should be a 1d array, got an array of shape ()" from sklearn/torch (e.g. after Data Cleaner).
        def _ensure_y_shape(y: np.ndarray, name: str, multilabel: bool) -> np.ndarray:
            if y.ndim == 0:
                raise ValueError(
                    f"Target '{name}' has shape () (scalar). Deep Learning expects 1D arrays. "
                    "This often happens when the target is wrong after preprocessing (e.g. Data Cleaner). "
                    "Ensure your pipeline passes proper train/test data with a target column, "
                    "and that Train/Test Split (or similar) outputs 'X' and 'y' correctly."
                )
            if multilabel:
                return y  # Keep 2D as-is; only scalar rejected above
            # Single-target: must be 1D
            if y.ndim == 2:
                if y.shape[1] == 1:
                    y = y.ravel()
                else:
                    raise ValueError(
                        f"Target '{name}' is 2D with {y.shape[1]} columns but problem type is not multilabel. "
                        "Select a single target column for binary/multi-class classification or regression."
                    )
            return np.atleast_1d(y).flatten()

        if not is_cnn_path:
            multilabel = target_type == "multilabel_classification"
            y_train_np = _ensure_y_shape(y_train_np, "y_train", multilabel)
            y_test_np = _ensure_y_shape(y_test_np, "y_test", multilabel)

        # Check for object dtype columns that can't be converted to tensors (MLP path only)
        if not is_cnn_path and X_train_np.dtype == np.object_:
            # Try to identify which columns are problematic
            if hasattr(X_train, 'columns'):
                object_cols = X_train.select_dtypes(include=['object']).columns.tolist()
                if object_cols:
                    raise ValueError(
                        f"Cannot convert data to tensors: columns {object_cols} still have object (string) dtype. "
                        "Please use 'Categorical Feature Encoding' node to encode ALL categorical columns, "
                        "or use 'Drop Columns' to remove non-numeric columns before training."
                    )
            # Try to convert to numeric, filling NaN for failures
            try:
                X_train_np = X_train_np.astype(np.float64)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Cannot convert training data to numeric format. "
                    "Ensure all categorical columns are encoded using 'Categorical Feature Encoding' node. "
                    f"Original error: {e}"
                ) from e
        
            if X_test_np.dtype == np.object_:
                try:
                    X_test_np = X_test_np.astype(np.float64)
                except (ValueError, TypeError) as e:
                    raise ValueError(
                        f"Cannot convert test data to numeric format. "
                        "Ensure all categorical columns are encoded. "
                        f"Original error: {e}"
                    ) from e

            if problem_type == "classification" and y_train_np is not None:
                if target_type == "multilabel_classification":
                    pass
                elif not np.issubdtype(y_train_np.dtype, np.number):
                    from sklearn.preprocessing import LabelEncoder
                    encoder = LabelEncoder()
                    y_train_np = encoder.fit_transform(y_train_np)
                    y_test_np = encoder.transform(y_test_np)
                    inferred_classes = int(len(encoder.classes_))
                    if output_dim != inferred_classes:
                        raise ValueError(
                            f"Output neurons ({output_dim}) do not match class count ({inferred_classes}). "
                            "Update target type or dataset."
                        )

            # Keep train data on CPU; DataLoader pins only CPU tensors. Move batches to device in the loop.
            X_train_tensor = torch.tensor(X_train_np, dtype=torch.float32)
            X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32)

            if problem_type == "classification":
                if target_type == "multilabel_classification":
                    y_train_tensor = torch.tensor(y_train_np, dtype=torch.float32)
                elif output_dim > 1:
                    y_train_tensor = torch.tensor(y_train_np, dtype=torch.long)
                else:
                    y_train_tensor = torch.tensor(y_train_np, dtype=torch.float32)
            else:
                y_train_tensor = torch.tensor(y_train_np, dtype=torch.float32)

            batch_size = int(instance.properties.get("batch_size", "32") or 32)
            epochs = int(instance.properties.get("epochs", "100") or 100)
            dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
            def _build_loader(bs: int) -> Any:
                return torch.utils.data.DataLoader(
                    dataset,
                    batch_size=max(1, int(bs)),
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )

            loader = _build_loader(batch_size)
            current_batch_size = batch_size

            # Prepare validation tensors once (validation loss uses fixed test set)
            y_test_tensor = None
            if problem_type == "classification":
                if target_type == "multilabel_classification":
                    y_test_tensor = torch.tensor(y_test_np, dtype=torch.float32)
                elif output_dim > 1:
                    y_test_tensor = torch.tensor(y_test_np, dtype=torch.long)
                else:
                    y_test_tensor = torch.tensor(y_test_np, dtype=torch.float32)
            else:
                y_test_tensor = torch.tensor(y_test_np, dtype=torch.float32)

            test_loader = None

        batch_size = int(instance.properties.get("batch_size", "32") or 32)
        epochs = int(instance.properties.get("epochs", "100") or 100)
        device_key = "cuda" if device.type == "cuda" else "cpu"
        device_display = gpu_name if device.type == "cuda" else "CPU"
        if cm:
            cm.set_last_compute_device(device_key)
        if hasattr(self, "_nn_training_callback") and self._nn_training_callback:
            self._nn_training_callback("start", {
                "total_epochs": epochs,
                "device": device_key,
                "device_name": device_display,
            })

        _nonblock = device.type == "cuda"

        # Detect which visualization nodes are present in the pipeline
        # Only enable metric computation for metrics that have corresponding visualization nodes
        _vis_nodes_present: set[str] = set()
        if hasattr(self, "_current_graph") and self._current_graph is not None:
            for n in self._current_graph.nodes.values():
                _vis_nodes_present.add(n.definition.type_name)

        _emit_train_loss = "dl_training_loss_graph" in _vis_nodes_present
        _emit_val_loss = "dl_validation_loss_graph" in _vis_nodes_present
        _emit_grad_norm = "dl_gradient_norm_graph" in _vis_nodes_present

        # Metric nodes (headless) wired to global bus - only enabled if visualization nodes exist
        bus = get_global_metric_bus()
        m_train_loss = TrainingLossMetricNode(bus=bus, enabled=_emit_train_loss, metric_id="training_loss")
        m_val_loss = ValidationLossMetricNode(bus=bus, every_n_steps=50, enabled=_emit_val_loss, metric_id="validation_loss")
        m_grad_norm = GradientNormMetricNode(bus=bus, enabled=_emit_grad_norm, metric_id="gradient_norm")

        # Latest status for graph overlays (epoch, val loss, accuracy, lr, grad norm)
        _last_val_loss: Optional[float] = None
        _last_accuracy: Optional[float] = None
        _last_grad_norm: Optional[float] = None

        # Mixed precision (optional; configured via live config; default OFF)
        use_amp = False
        scaler = None
        if device.type == "cuda":
            try:
                from torch.cuda.amp import GradScaler

                if live_cfg.enabled and live_cfg.amp_enabled:
                    use_amp = True
                    init_scale = float(live_cfg.loss_scale) if (live_cfg.loss_scale is not None) else 65536.0
                    scaler = GradScaler(init_scale=init_scale)
            except Exception:
                use_amp = False
                scaler = None

        try:
            for epoch in range(epochs):
                # Cancellation check (stop training promptly)
                if self.is_cancel_requested():
                    if hasattr(self, "_nn_training_callback") and self._nn_training_callback:
                        self._nn_training_callback("cancelled", {"epoch": epoch, "step": 0})
                    raise RuntimeError("Training cancelled by user")

                # Apply boundary-only live changes (batch size, optimizer rebuild, scheduler rebuild, scaler rebuild)
                live_cfg = live_ctl.snapshot()
                if live_cfg.enabled:
                    # Batch size at epoch boundary
                    if live_cfg.batch_size is not None:
                        try:
                            desired_bs = max(1, int(live_cfg.batch_size))
                            if desired_bs != current_batch_size:
                                loader = _build_loader(desired_bs)
                                current_batch_size = desired_bs
                        except Exception:
                            pass

                    # Optimizer rebuild at epoch boundary if requested
                    desired_opt = (live_cfg.optimizer or current_optimizer_name).lower()
                    desired_lr = float(live_cfg.learning_rate) if (live_cfg.learning_rate is not None) else current_lr
                    desired_wd = float(live_cfg.weight_decay) if (live_cfg.weight_decay is not None) else current_wd

                    # Rebuild if type changed (or if betas/momentum/eps changed for current type)
                    needs_rebuild = desired_opt != current_optimizer_name
                    if needs_rebuild:
                        optimizer = _build_optimizer(desired_opt, desired_lr, desired_wd, live_cfg)
                        current_optimizer_name = desired_opt
                        current_lr = desired_lr
                        current_wd = desired_wd
                        scheduler = _build_scheduler(optimizer, live_cfg)
                        current_sched_type = (live_cfg.lr_schedule or "none").lower()
                        current_sched_step_size = live_cfg.step_size
                        current_sched_gamma = live_cfg.gamma
                    else:
                        # Keep optimizer but update lr/wd immediately via param_groups
                        for pg in optimizer.param_groups:
                            pg["lr"] = desired_lr
                            pg["weight_decay"] = desired_wd
                        current_lr = desired_lr
                        current_wd = desired_wd

                    # Scheduler rebuild at epoch boundary if params changed
                    desired_sched = (live_cfg.lr_schedule or "none").lower() if live_cfg.lr_schedule is not None else current_sched_type
                    desired_step_size = live_cfg.step_size if live_cfg.step_size is not None else current_sched_step_size
                    desired_gamma = live_cfg.gamma if live_cfg.gamma is not None else current_sched_gamma
                    if desired_sched != current_sched_type or desired_step_size != current_sched_step_size or desired_gamma != current_sched_gamma:
                        scheduler = _build_scheduler(optimizer, live_cfg)
                        current_sched_type = desired_sched
                        current_sched_step_size = desired_step_size
                        current_sched_gamma = desired_gamma

                    # AMP/scaler rebuild at epoch boundary if changed
                    if device.type == "cuda":
                        desired_amp = bool(live_cfg.amp_enabled) if live_cfg.amp_enabled is not None else use_amp
                        desired_scale = float(live_cfg.loss_scale) if live_cfg.loss_scale is not None else None
                        if desired_amp and not use_amp:
                            try:
                                from torch.cuda.amp import GradScaler

                                use_amp = True
                                scaler = GradScaler(init_scale=desired_scale or 65536.0)
                            except Exception:
                                use_amp = False
                                scaler = None
                        elif not desired_amp and use_amp:
                            use_amp = False
                            scaler = None
                        elif desired_amp and use_amp and desired_scale is not None:
                            # Recreate scaler to reflect new scale (best-effort)
                            try:
                                from torch.cuda.amp import GradScaler

                                scaler = GradScaler(init_scale=desired_scale)
                            except Exception:
                                pass

                model.train()
                total_loss = 0.0
                for xb, yb in loader:
                    if self.is_cancel_requested():
                        if hasattr(self, "_nn_training_callback") and self._nn_training_callback:
                            self._nn_training_callback("cancelled", {"epoch": epoch, "step": 0})
                        raise RuntimeError("Training cancelled by user")

                    xb = xb.to(device, non_blocking=_nonblock)
                    yb = yb.to(device, non_blocking=_nonblock)
                    optimizer.zero_grad(set_to_none=True)

                    # Live config snapshot (frequent, but cheap)
                    live_cfg = live_ctl.snapshot()
                    if live_cfg.enabled:
                        # Apply immediate LR/WD changes
                        if live_cfg.learning_rate is not None:
                            try:
                                lr_now = float(live_cfg.learning_rate)
                                for pg in optimizer.param_groups:
                                    pg["lr"] = lr_now
                                current_lr = lr_now
                            except Exception:
                                pass
                        if live_cfg.weight_decay is not None:
                            try:
                                wd_now = float(live_cfg.weight_decay)
                                for pg in optimizer.param_groups:
                                    pg["weight_decay"] = wd_now
                                current_wd = wd_now
                            except Exception:
                                pass

                    if use_amp and scaler is not None:
                        try:
                            from torch.cuda.amp import autocast
                        except Exception:
                            autocast = None
                        if autocast is not None:
                            with autocast():
                                preds = model(xb)
                                if loss_name == "binary_crossentropy" and output_dim <= 1:
                                    preds = preds.squeeze()
                                loss = criterion(preds, yb)
                        else:
                            preds = model(xb)
                            if loss_name == "binary_crossentropy" and output_dim <= 1:
                                preds = preds.squeeze()
                            loss = criterion(preds, yb)
                    else:
                        preds = model(xb)
                        if loss_name == "binary_crossentropy" and output_dim <= 1:
                            preds = preds.squeeze()
                        loss = criterion(preds, yb)

                    l1_strength = float(init_reg.get("l1", 0.0) or 0.0)
                    if l1_strength > 0:
                        l1_penalty = 0.0
                        for param in model.parameters():
                            l1_penalty += param.abs().sum()
                        loss = loss + (l1_strength * l1_penalty)
                    # Global training step for metric emission and validation cadence
                    if not hasattr(self, "_dl_global_step"):
                        self._dl_global_step = 0
                    self._dl_global_step += 1
                    global_step = int(self._dl_global_step)

                    if use_amp and scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    # Compute gradient norm metric (global L2) after backward, before clipping
                    grad_norm = None
                    try:
                        total_sq = 0.0
                        for p in model.parameters():
                            if p.grad is None:
                                continue
                            g = p.grad.detach()
                            total_sq += float(g.float().pow(2).sum().item())
                        grad_norm = float(total_sq ** 0.5) if total_sq > 0.0 else 0.0
                        _last_grad_norm = grad_norm
                        m_grad_norm.on_step(step=global_step, context={"gradient_norm": grad_norm})
                    except Exception:
                        pass

                    # Live gradient clipping (immediate)
                    live_cfg = live_ctl.snapshot()
                    if live_cfg.enabled and live_cfg.grad_clip_enabled:
                        try:
                            mode = (live_cfg.grad_clip_mode or "norm").lower()
                            clip_val = float(live_cfg.grad_clip_value) if live_cfg.grad_clip_value is not None else None
                            if clip_val is not None and clip_val > 0:
                                if mode == "value":
                                    torch.nn.utils.clip_grad_value_(model.parameters(), clip_val)
                                else:
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
                        except Exception:
                            pass

                    if use_amp and scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

                    total_loss += float(loss.item())

                    # Emit training loss every step
                    m_train_loss.on_step(step=global_step, context={"training_loss": float(loss.item())})

                    # Emit validation loss every 50 steps using fixed test set; compute accuracy for overlay
                    if (global_step % 50) == 0:
                        try:
                            model.eval()
                            with torch.no_grad():
                                if is_cnn_path and test_loader is not None:
                                    vloss_sum, vn, correct = 0.0, 0, 0
                                    for xb, yb in test_loader:
                                        xb = xb.to(device, non_blocking=_nonblock)
                                        yb = yb.to(device, non_blocking=_nonblock)
                                        vpred = model(xb)
                                        if loss_name == "binary_crossentropy" and output_dim <= 1:
                                            vpred = vpred.squeeze()
                                        vloss_sum += criterion(vpred, yb).item() * xb.size(0)
                                        if problem_type == "classification" and output_dim > 1:
                                            correct += (vpred.argmax(dim=1) == yb).sum().item()
                                        elif problem_type == "classification" and output_dim <= 1:
                                            correct += ((vpred.squeeze() > 0).long() == yb.long()).sum().item()
                                        vn += xb.size(0)
                                    if vn > 0:
                                        _last_val_loss = float(vloss_sum / vn)
                                        _last_accuracy = float(correct / vn) if problem_type == "classification" else None
                                        m_val_loss.on_step(step=global_step, context={"validation_loss": _last_val_loss})
                                elif X_test_tensor is not None:
                                    X_test_dev = X_test_tensor.to(device, non_blocking=_nonblock)
                                    y_test_dev = y_test_tensor.to(device, non_blocking=_nonblock) if y_test_tensor is not None else None
                                    vpred = model(X_test_dev)
                                    if loss_name == "binary_crossentropy" and output_dim <= 1:
                                        vpred = vpred.squeeze()
                                    if y_test_dev is not None:
                                        vloss = criterion(vpred, y_test_dev).item()
                                        _last_val_loss = float(vloss)
                                        if problem_type == "classification":
                                            if output_dim > 1:
                                                _last_accuracy = float((vpred.argmax(dim=1) == y_test_dev).float().mean().item())
                                            else:
                                                _last_accuracy = float(((vpred.squeeze() > 0).long() == y_test_dev.long()).float().mean().item())
                                        else:
                                            _last_accuracy = None
                                        m_val_loss.on_step(step=global_step, context={"validation_loss": float(vloss)})
                            model.train()
                        except Exception:
                            try:
                                model.train()
                            except Exception:
                                pass

                    # Status for graph overlays (epoch, step, losses, accuracy, lr, grad norm)
                    current_lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else None
                    bus.publish_status(
                        step=global_step,
                        epoch=epoch + 1,
                        train_loss=float(loss.item()),
                        val_loss=_last_val_loss,
                        accuracy=_last_accuracy,
                        lr=current_lr,
                        grad_norm=_last_grad_norm,
                    )

                avg_loss = total_loss / max(len(loader), 1)
                if hasattr(self, "_nn_training_callback") and self._nn_training_callback:
                    self._nn_training_callback("progress", {"epoch": epoch + 1, "loss": avg_loss})

                # Scheduler step at epoch boundary (if configured)
                if scheduler is not None:
                    try:
                        scheduler.step()
                    except Exception:
                        pass

            if hasattr(self, "_nn_training_callback") and self._nn_training_callback:
                self._nn_training_callback("complete", {})

            model.eval()
            with torch.no_grad():
                if is_cnn_path and test_loader is not None:
                    pred_list = []
                    for xb, _ in test_loader:
                        xb = xb.to(device, non_blocking=_nonblock)
                        pred_list.append(model(xb).cpu().numpy())
                    preds = np.concatenate(pred_list, axis=0)
                else:
                    X_test_dev = X_test_tensor.to(device, non_blocking=_nonblock)
                    preds = model(X_test_dev).cpu().numpy()

            if problem_type == "classification":
                if target_type == "multilabel_classification":
                    y_pred = (1 / (1 + np.exp(-preds)))
                    y_pred = (y_pred >= 0.5).astype(int)
                elif output_dim > 1:
                    y_pred = np.argmax(preds, axis=1)
                else:
                    y_pred = (1 / (1 + np.exp(-preds))).flatten()
                    y_pred = (y_pred >= 0.5).astype(int)
            else:
                y_pred = preds.flatten()

            metrics = {}
            if y_test is not None:
                if problem_type == "classification":
                    metrics["accuracy"] = float(accuracy_score(y_test_np, y_pred))
                else:
                    metrics["mse"] = float(mean_squared_error(y_test_np, y_pred))

            model_payload = {
                "algorithm": "DeepLearning",
                "problem_type": problem_type,
                "dataset_id": model_graph.get("dataset_id") or test_payload.get("dataset_id"),
                "dataset_name": model_graph.get("dataset_name") or test_payload.get("dataset_name"),
                "y_true": y_test_np,
                "y_pred": y_pred,
                "metrics": metrics,
                "target_column": target_column,
                "target_columns": target_columns,
                "target_type": target_type,
            }
            if metrics:
                metrics_text = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
                model_payload["_console_output"] = f"[DL Training] {metrics_text}"
            return NodeExecutionResult(
                outputs={
                    "training_config": {
                        "model_graph": model_graph,
                        "init_regularization": init_reg,
                        "metrics": metrics,
                    },
                    "model": model_payload,
                }
            )
        finally:
            if _prev_priority is not None:
                try:
                    import psutil
                    psutil.Process().nice(_prev_priority)
                except Exception:
                    pass

    def _exec_dl_evaluation_inference(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        model_payload = inputs.get("model") or {}
        metrics_requested = instance.properties.get("metrics", "accuracy,loss")
        metrics_list = [m.strip().lower() for m in metrics_requested.split(",") if m.strip()]

        y_true = model_payload.get("y_true")
        y_pred = model_payload.get("y_pred")
        problem_type = model_payload.get("problem_type", "classification")
        metrics = {}
        if y_true is not None and y_pred is not None:
            if "accuracy" in metrics_list and problem_type == "classification":
                metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
            if "loss" in metrics_list:
                metrics["loss"] = float(mean_squared_error(y_true, y_pred))
        evaluation = {
            "metrics": metrics,
            "problem_type": problem_type,
            "dataset_name": model_payload.get("dataset_name"),
        }
        console_output = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()]) or "No metrics"
        evaluation["_console_output"] = f"[DL Evaluation] {console_output}"

        return NodeExecutionResult(
            outputs={
                "evaluation": evaluation,
                "console_output": evaluation,
            }
        )

    def _get_eval_data_from_model(
        self,
        model_payload: Dict[str, Any],
        test_data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any, Any, Optional[str], Any]:
        """Get evaluation data (y_true, y_pred, X_test, problem_type, estimator) from a model payload.

        Used by Metrics and model-evaluation viz nodes (Phase 2/3). Prefer data already on the
        model payload (from training with train/test). If test_data is provided and model is
        missing y_pred or X_test, use test_data and optionally run estimator.predict(X).

        Returns:
            (y_true, y_pred, X_test, problem_type, estimator). Any element may be None if
            not available. Caller should validate before use.
        """
        estimator = model_payload.get("estimator")
        _x = model_payload.get("X_test")
        _tx = model_payload.get("test_X")
        X_test = _x if _x is not None else _tx
        y_true = model_payload.get("y_true")
        y_pred = model_payload.get("y_pred")
        raw_pt = model_payload.get("problem_type")
        problem_type = raw_pt if isinstance(raw_pt, str) else None

        if test_data is not None and isinstance(test_data, dict):
            test_X = test_data.get("X")
            test_y = test_data.get("y")
            if test_y is not None:
                y_true = test_y
            if test_X is not None:
                X_test = test_X
            pt = test_data.get("problem_type")
            if problem_type is None and isinstance(pt, str):
                problem_type = pt
            if y_pred is None and estimator is not None and test_X is not None:
                try:
                    y_pred = estimator.predict(test_X)
                except Exception:
                    pass

        return (y_true, y_pred, X_test, problem_type, estimator)

    def _exec_metrics(self, inputs: Dict[str, Any], instance: NodeInstance, graph: GraphModel) -> NodeExecutionResult:
        """Execute metrics node, supporting multiple model inputs."""
        # Get all model inputs (either from inputs dict or by checking connections)
        model_inputs = inputs.get("models", [])
        
        # Fallback: if no models list, try single model input (backward compatibility)
        if not model_inputs:
            single_model = inputs.get("model")
            if single_model:
                model_inputs = [single_model]
        
        # If still no models, collect from connections
        if not model_inputs:
            for connection in graph.connections:
                if connection.target_node == instance.node_id and connection.source_port == "model":
                    source_key = (connection.source_node, "model")
                    if source_key in self._current_port_values:
                        model_inputs.append(self._current_port_values[source_key])
        
        if not model_inputs:
            raise ValueError("Metrics node requires at least one model input")
        
        test_payload = inputs.get("test_data")
        all_metrics_results = []
        
        # Process each model
        for idx, model_payload in enumerate(model_inputs):
            if not isinstance(model_payload, dict):
                continue
                
            y_true = model_payload.get("y_true")
            if test_payload and "y" in test_payload:
                y_true = test_payload["y"]
            
            if y_true is None:
                continue
                
            y_pred = model_payload.get("y_pred")
            if y_pred is None:
                continue
            
            problem_type = model_payload.get("problem_type") or (test_payload and test_payload.get("problem_type"))
            if problem_type is None:
                problem_type = "classification" if len(np.unique(y_true)) <= 20 else "regression"

            # Get model name/algorithm
            model_name = model_payload.get("algorithm", f"Model {idx + 1}")
            model_node_id = model_payload.get("node_id")
            
            if problem_type == "clustering":
                test_X = model_payload.get("test_X")
                if test_payload and "X" in test_payload:
                    test_X = test_payload["X"]
                if test_X is not None:
                    try:
                        silhouette = float(silhouette_score(test_X, y_pred))
                        metrics = {
                            "problem_type": "clustering",
                            "silhouette_score": silhouette,
                            "model_name": model_name,
                            "node_id": model_node_id or f"model_{idx}",
                        }
                    except Exception:  # noqa: BLE001
                        metrics = {
                            "problem_type": "clustering",
                            "silhouette_score": None,
                            "model_name": model_name,
                            "node_id": model_node_id or f"model_{idx}",
                        }
                else:
                    metrics = {
                        "problem_type": "clustering",
                        "silhouette_score": None,
                        "model_name": model_name,
                        "node_id": model_node_id or f"model_{idx}",
                    }
            elif problem_type == "regression":
                metrics = {
                    "problem_type": "regression",
                    "mae": float(mean_absolute_error(y_true, y_pred)),
                    "mse": float(mean_squared_error(y_true, y_pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                    "r2": float(r2_score(y_true, y_pred)),
                    "model_name": model_name,
                    "node_id": model_node_id or f"model_{idx}",
                }
            else:
                cm = confusion_matrix(y_true, y_pred)
                report_dict = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
                metrics = {
                    "problem_type": "classification",
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "report": report_dict,
                    "report_text": classification_report(y_true, y_pred, zero_division=0),
                    "confusion_matrix": cm.tolist(),
                    "labels": list(report_dict.keys()),
                    "model_name": model_name,
                    "node_id": model_node_id or f"model_{idx}",
                }
            all_metrics_results.append(metrics)
        
        # Return all metrics as a dict keyed by model/node_id
        metrics_dict = {m["node_id"]: m for m in all_metrics_results}
        return NodeExecutionResult(outputs={"results": metrics_dict if len(metrics_dict) > 1 else all_metrics_results[0] if all_metrics_results else {}, "all_models": metrics_dict})

    # Graph execution methods --------------------------------------------------
    
    def _apply_smoothing(self, data: np.ndarray, properties: Dict[str, Any]) -> np.ndarray:
        """Apply smoothing to data based on properties."""
        smoothing_enabled = properties.get("smoothing_enabled", "false").lower() == "true"
        if not smoothing_enabled:
            return data
        
        smoothing_method = properties.get("smoothing_method", "none")
        if smoothing_method == "none":
            return data
        
        if len(data) < 2:
            return data  # Can't smooth with less than 2 points
        
        try:
            if smoothing_method == "moving_average":
                window = int(properties.get("smoothing_window", "5"))
                window = max(3, min(window, len(data) // 2))  # Ensure valid window size
                if window >= len(data):
                    return data
                # Simple moving average
                smoothed = np.convolve(data, np.ones(window) / window, mode='same')
                return smoothed
            
            elif smoothing_method == "exponential":
                alpha = float(properties.get("smoothing_alpha", "0.3"))
                alpha = max(0.0, min(1.0, alpha))  # Clamp between 0 and 1
                smoothed = np.zeros_like(data)
                smoothed[0] = data[0]
                for i in range(1, len(data)):
                    smoothed[i] = alpha * data[i] + (1 - alpha) * smoothed[i-1]
                return smoothed
            
            elif smoothing_method == "savgol":
                if not SCIPY_AVAILABLE or savgol_filter is None:
                    # Fallback to moving average if scipy not available
                    window = int(properties.get("smoothing_window", "5"))
                    window = max(3, min(window, len(data) // 2))
                    if window >= len(data):
                        return data
                    return np.convolve(data, np.ones(window) / window, mode='same')
                
                window = int(properties.get("smoothing_window", "5"))
                polyorder = int(properties.get("smoothing_polyorder", "3"))
                window = max(polyorder + 1, min(window, len(data)))  # Window must be > polyorder
                if window >= len(data):
                    window = len(data) - 1 if len(data) > 1 else 1
                if window < polyorder + 1:
                    polyorder = max(1, window - 1)
                # Ensure window is odd
                if window % 2 == 0:
                    window -= 1
                if window < 3:
                    return data
                return savgol_filter(data, window, polyorder)
            
            elif smoothing_method == "gaussian":
                if not SCIPY_AVAILABLE or gaussian_filter1d is None:
                    # Fallback to moving average if scipy not available
                    window = int(properties.get("smoothing_window", "5"))
                    window = max(3, min(window, len(data) // 2))
                    if window >= len(data):
                        return data
                    return np.convolve(data, np.ones(window) / window, mode='same')
                
                sigma = float(properties.get("smoothing_sigma", "1.0"))
                sigma = max(0.1, min(10.0, sigma))
                return gaussian_filter1d(data, sigma=sigma)
            
            elif smoothing_method == "custom":
                # Custom expression smoothing - evaluate user expression
                expression = properties.get("smoothing_expression", "")
                if not expression.strip():
                    return data
                
                try:
                    # Create a safe evaluation context
                    safe_dict = {
                        "np": np,
                        "data": data,
                        "y": data,  # Alias for convenience
                        "len": len,
                        "array": np.array,
                    }
                    # Evaluate expression (should return smoothed array)
                    smoothed = eval(expression, {"__builtins__": {}}, safe_dict)
                    if isinstance(smoothed, np.ndarray) and smoothed.shape == data.shape:
                        return smoothed
                    else:
                        print(f"Warning: Custom smoothing expression did not return valid array, using original data")
                        return data
                except Exception as e:
                    print(f"Warning: Error evaluating custom smoothing expression: {e}, using original data")
                    return data
            
            return data
        except Exception as e:
            print(f"Warning: Error applying smoothing ({smoothing_method}): {e}, using original data")
            return data

    def _exec_render_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Collect plot_specs from inputs, register each with GraphManager, store graph_ids for Chart Renderer tab."""
        specs = inputs.get("plot_spec")
        if not specs or not isinstance(specs, list):
            return NodeExecutionResult(outputs={})
        if not self.graph_manager:
            return NodeExecutionResult(outputs={})
        graph_ids = []
        for spec in specs:
            if not isinstance(spec, dict) or not spec.get("plot_type"):
                continue
            title = spec.get("title", "Chart")
            plot_type = spec.get("plot_type", "unknown")
            node_id = spec.get("node_id", instance.node_id)
            gid = self.graph_manager.add_widget_data(
                spec,
                node_id=node_id,
                title=title,
                plot_type=plot_type,
                graph_id=None,
                auto_open=False,
            )
            graph_ids.append(gid)
        self.graph_manager.set_last_render_graph_ids(graph_ids)
        return NodeExecutionResult(outputs={})

    def _exec_roc_curve(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build ROC curve plot_spec from model(s) and optional test_data. Classification only."""
        from .plot_spec import make_spec
        model_inputs = inputs.get("models", [])
        single = inputs.get("model")
        if not model_inputs and single is not None and isinstance(single, dict):
            model_inputs = [single]
        if not model_inputs:
            raise ValueError("ROC Curve requires at least one model input")
        
        # Filter out invalid model payloads (e.g. DataFrames connected by mistake)
        valid_inputs = []
        for m in model_inputs:
            if isinstance(m, dict):
                valid_inputs.append(m)
            else:
                # Log warning or just skip
                pass
        model_inputs = valid_inputs
        
        if not model_inputs:
             raise ValueError("ROC Curve: Connected input is not a valid model payload. Please connect a trained model.")
        test_data = inputs.get("test_data")
        curves = []
        curve_color = (instance.properties.get("curve_color") or "#4ec9b0").strip()
        if not curve_color.startswith("#"):
            curve_color = "#4ec9b0"
        show_auc = instance.properties.get("show_auc", "true").lower() == "true"
        for idx, model_payload in enumerate(model_inputs):
            if not isinstance(model_payload, dict):
                continue
            y_true, y_pred, X_test, problem_type, estimator = self._get_eval_data_from_model(
                model_payload, test_data
            )
            if not isinstance(problem_type, str) or problem_type != "classification":
                continue
            if y_true is None or estimator is None:
                continue
            if X_test is None:
                continue
            try:
                if hasattr(estimator, "predict_proba"):
                    y_score = estimator.predict_proba(X_test)
                else:
                    continue
            except Exception:
                continue
            y_true = np.asarray(y_true)
            n_classes = len(np.unique(y_true))
            label = model_payload.get("algorithm", f"Model {idx + 1}")
            if n_classes == 2:
                if y_score.shape[1] == 2:
                    y_pos = y_score[:, 1]
                else:
                    y_pos = y_score.ravel()
                fpr, tpr, _ = roc_curve(y_true, y_pos)
                roc_auc = float(auc(fpr, tpr))
            else:
                from sklearn.preprocessing import label_binarize
                classes = np.unique(y_true)
                y_true_bin = label_binarize(y_true, classes=classes)
                if y_score.shape[1] != len(classes):
                    continue
                fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
                roc_auc = float(auc(fpr, tpr))
            curves.append({
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "label": label,
                "auc": roc_auc,
            })
        if not curves:
            raise ValueError(
                "ROC Curve: no valid classification model with predict_proba. "
                "Connect a trained classifier (e.g. Random Forest, Logistic Regression) or provide test_data."
            )
        title = instance.properties.get("title", "").strip() or "ROC Curve"
        spec = make_spec(
            plot_type="roc_curve",
            title=title,
            node_id=instance.node_id,
            curves=curves,
            curve_color=curve_color,
            show_auc=show_auc,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_pr_curve(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build Precision-Recall curve plot_spec from model(s) and optional test_data. Classification only."""
        from .plot_spec import make_spec
        model_inputs = inputs.get("models", [])
        single = inputs.get("model")
        if not model_inputs and single is not None and isinstance(single, dict):
            model_inputs = [single]
        if not model_inputs:
            raise ValueError("Precision-Recall Curve requires at least one model input")

        # Filter out invalid model payloads
        valid_inputs = []
        for m in model_inputs:
            if isinstance(m, dict):
                valid_inputs.append(m)
        model_inputs = valid_inputs

        if not model_inputs:
             raise ValueError("Precision-Recall Curve: Connected input is not a valid model payload. Please connect a trained model.")
        test_data = inputs.get("test_data")
        curves = []
        curve_color = (instance.properties.get("curve_color") or "#4ec9b0").strip()
        if not curve_color.startswith("#"):
            curve_color = "#4ec9b0"
        show_auc_ap = instance.properties.get("show_auc_ap", "true").lower() == "true"
        for idx, model_payload in enumerate(model_inputs):
            if not isinstance(model_payload, dict):
                continue
            y_true, y_pred, X_test, problem_type, estimator = self._get_eval_data_from_model(
                model_payload, test_data
            )
            if not isinstance(problem_type, str) or problem_type != "classification":
                continue
            if y_true is None or estimator is None:
                continue
            if X_test is None:
                continue
            try:
                if hasattr(estimator, "predict_proba"):
                    y_score = estimator.predict_proba(X_test)
                else:
                    continue
            except Exception:
                continue
            y_true = np.asarray(y_true)
            n_classes = len(np.unique(y_true))
            label = model_payload.get("algorithm", f"Model {idx + 1}")
            if n_classes == 2:
                if y_score.shape[1] == 2:
                    y_pos = y_score[:, 1]
                else:
                    y_pos = y_score.ravel()
                precision, recall, _ = precision_recall_curve(y_true, y_pos)
                ap = float(average_precision_score(y_true, y_pos))
            else:
                from sklearn.preprocessing import label_binarize
                classes = np.unique(y_true)
                y_true_bin = label_binarize(y_true, classes=classes)
                if y_score.shape[1] != len(classes):
                    continue
                precision, recall, _ = precision_recall_curve(y_true_bin.ravel(), y_score.ravel())
                ap = float(average_precision_score(y_true_bin.ravel(), y_score.ravel()))
            curves.append({
                "precision": np.asarray(precision).tolist(),
                "recall": np.asarray(recall).tolist(),
                "label": label,
                "ap": ap,
            })
        if not curves:
            raise ValueError(
                "Precision-Recall Curve: no valid classification model with predict_proba. "
                "Connect a trained classifier or provide test_data."
            )
        title = instance.properties.get("title", "").strip() or "Precision-Recall Curve"
        spec = make_spec(
            plot_type="pr_curve",
            title=title,
            node_id=instance.node_id,
            curves=curves,
            curve_color=curve_color,
            show_auc_ap=show_auc_ap,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_confusion_matrix(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build confusion matrix plot_spec from model and optional test_data. Classification only."""
        from .plot_spec import make_spec
        model_payload = inputs.get("model")
        if not model_payload or not isinstance(model_payload, dict):
            raise ValueError("Confusion Matrix requires a model input")
        test_data = inputs.get("test_data")
        y_true, y_pred, _X_test, problem_type, _estimator = self._get_eval_data_from_model(
            model_payload, test_data
        )
        if not isinstance(problem_type, str) or problem_type != "classification":
            raise ValueError(
                "Confusion Matrix is for classification only. Connect a classifier and test_data with labels."
            )
        if y_true is None or y_pred is None:
            raise ValueError(
                "Confusion Matrix needs y_true and y_pred. Connect a trained model and test_data (e.g. test output of Train/Test Split)."
            )
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
        if isinstance(labels[0], (np.floating, float)):
            labels = [float(x) for x in labels]
        matrix = confusion_matrix(y_true, y_pred, labels=labels if labels else None)
        normalized = instance.properties.get("normalized", "false").lower() == "true"
        if normalized:
            with np.errstate(divide="ignore", invalid="ignore"):
                row_sums = matrix.sum(axis=1, keepdims=True)
                matrix = np.where(row_sums > 0, matrix.astype(float) / row_sums, 0.0)
        per_class_breakdown = instance.properties.get("per_class_breakdown", "true").lower() == "true"
        breakdown = []
        if per_class_breakdown and len(labels) <= 50:
            try:
                zero_division = 0.0
                p = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=zero_division)
                r = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=zero_division)
                f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=zero_division)
                for i, label in enumerate(labels):
                    breakdown.append({
                        "label": str(label),
                        "precision": float(p[i]) if i < len(p) else None,
                        "recall": float(r[i]) if i < len(r) else None,
                        "f1": float(f1[i]) if i < len(f1) else None,
                    })
            except Exception:
                breakdown = []
        color_scheme = (instance.properties.get("color_scheme") or instance.properties.get("colormap") or "#4ec9b0").strip()
        if not color_scheme.startswith("#"):
            color_scheme = "#4ec9b0"
        title = instance.properties.get("title", "").strip() or "Confusion Matrix"
        spec = make_spec(
            plot_type="confusion_matrix",
            title=title,
            node_id=instance.node_id,
            matrix=matrix.tolist(),
            labels=[str(x) for x in labels],
            normalized=normalized,
            per_class_breakdown=breakdown,
            color_scheme=color_scheme,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_residual_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build residual plot plot_spec from model and optional test_data. Regression only."""
        from .plot_spec import make_spec
        model_payload = inputs.get("model")
        if not model_payload or not isinstance(model_payload, dict):
            raise ValueError("Residual Plot requires a model input")
        test_data = inputs.get("test_data")
        y_true, y_pred, _X_test, problem_type, _estimator = self._get_eval_data_from_model(
            model_payload, test_data
        )
        if not isinstance(problem_type, str) or problem_type != "regression":
            title = instance.properties.get("title", "").strip() or "Residual Plot"
            spec = make_spec(
                plot_type="placeholder_message",
                title=title,
                node_id=instance.node_id,
                message="Regression only. Connect a regressor and test_data.",
            )
            return NodeExecutionResult(outputs={"graph_output": spec})
        if y_true is None or y_pred is None:
            raise ValueError(
                "Residual Plot needs y_true and y_pred. Connect a trained regressor and test_data."
            )
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        residuals = y_true - y_pred
        zero_line = instance.properties.get("zero_line", "true").lower() == "true"
        point_color = (instance.properties.get("point_color") or "#4ec9b0").strip()
        if not point_color.startswith("#"):
            point_color = "#4ec9b0"
        title = instance.properties.get("title", "").strip() or "Residual Plot"
        spec = make_spec(
            plot_type="residual_plot",
            title=title,
            node_id=instance.node_id,
            y_pred=y_pred.tolist(),
            residuals=residuals.tolist(),
            zero_line=zero_line,
            point_color=point_color,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_prediction_vs_actual(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build prediction vs actual scatter plot_spec. Regression only."""
        from .plot_spec import make_spec
        model_payload = inputs.get("model")
        if not model_payload or not isinstance(model_payload, dict):
            raise ValueError("Prediction vs Actual requires a model input")
        test_data = inputs.get("test_data")
        y_true, y_pred, _X_test, problem_type, _estimator = self._get_eval_data_from_model(
            model_payload, test_data
        )
        if not isinstance(problem_type, str) or problem_type != "regression":
            title = instance.properties.get("title", "").strip() or "Prediction vs Actual"
            spec = make_spec(
                plot_type="placeholder_message",
                title=title,
                node_id=instance.node_id,
                message="Regression only. Connect a regressor and test_data.",
            )
            return NodeExecutionResult(outputs={"graph_output": spec})
        if y_true is None or y_pred is None:
            raise ValueError(
                "Prediction vs Actual needs y_true and y_pred. Connect a trained regressor and test_data."
            )
        y_true = np.asarray(y_true, dtype=np.float64).tolist()
        y_pred = np.asarray(y_pred, dtype=np.float64).tolist()
        show_diagonal = instance.properties.get("show_diagonal", "true").lower() == "true"
        point_color = (instance.properties.get("point_color") or "#4ec9b0").strip()
        if not point_color.startswith("#"):
            point_color = "#4ec9b0"
        title = instance.properties.get("title", "").strip() or "Prediction vs Actual"
        spec = make_spec(
            plot_type="prediction_vs_actual",
            title=title,
            node_id=instance.node_id,
            y_true=y_true,
            y_pred=y_pred,
            show_diagonal=show_diagonal,
            point_color=point_color,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_histogram(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Compute histogram from dataframe column and output a plot_spec."""
        from .plot_spec import make_spec
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Histogram requires dataframe input")
        df: pd.DataFrame = payload["data"]
        column = instance.properties.get("column", "").strip()
        if not column or column not in df.columns:
            raise ValueError("Histogram requires a valid numeric column selected")
        try:
            bins = int(instance.properties.get("bins", "30"))
            bins = max(2, min(500, bins))
        except (ValueError, TypeError):
            bins = 30
        density = instance.properties.get("density", "false").lower() == "true"
        log_scale = instance.properties.get("log_scale", "false").lower() == "true"
        cumulative = instance.properties.get("cumulative", "false").lower() == "true"
        series = df[column].dropna()
        if series.empty:
            bin_edges = np.linspace(0, 1, bins + 1)
            counts = np.zeros(bins)
        else:
            if log_scale:
                series = series[series > 0]
                if series.empty:
                    bin_edges = np.linspace(0, 1, bins + 1)
                    counts = np.zeros(bins)
                else:
                    bin_edges = np.logspace(
                        np.log10(series.min()),
                        np.log10(series.max()),
                        bins + 1,
                    )
                    counts, _ = np.histogram(series, bins=bin_edges, density=density)
            else:
                counts, bin_edges = np.histogram(series, bins=bins, density=density)
            if cumulative:
                counts = np.cumsum(counts)
        title = instance.properties.get("title", "") or f"Histogram: {column}"
        bar_color = (instance.properties.get("bar_color") or "#4ec9b0").strip()
        if not bar_color.startswith("#"):
            bar_color = "#4ec9b0"
        payload = inputs.get("dataframe")
        dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
        chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        y_axis_label = "Density" if density else "Count"
        spec = make_spec(
            plot_type="histogram",
            title=title,
            node_id=instance.node_id,
            column=column,
            bins=bins,
            density=density,
            log_scale=log_scale,
            cumulative=cumulative,
            bar_color=bar_color,
            bin_edges=bin_edges.tolist(),
            counts=counts.tolist(),
            x_axis_label=column,
            y_axis_label=y_axis_label,
            dataset_name=dataset_name,
            chart_date=chart_date,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_scatter_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build scatter plot_spec from dataframe and properties; output for Chart Renderer (Phase 3)."""
        from .plot_spec import make_spec
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Scatter Plot requires dataframe input")
        df: pd.DataFrame = payload["data"]
        x_col = (instance.properties.get("x_column") or "").strip()
        y_col = (instance.properties.get("y_column") or "").strip()
        if not x_col or x_col not in df.columns:
            raise ValueError("Scatter Plot requires a valid X column selected")
        if not y_col or y_col not in df.columns:
            raise ValueError("Scatter Plot requires a valid Y column selected")
        color_by = (instance.properties.get("color_by") or "").strip()
        title = (instance.properties.get("title") or "").strip() or f"Scatter: {x_col} vs {y_col}"
        x_label = (instance.properties.get("x_label") or "").strip() or x_col
        y_label = (instance.properties.get("y_label") or "").strip() or y_col
        point_color = (instance.properties.get("point_color") or "#007acc").strip()
        if not point_color.startswith("#"):
            point_color = "#007acc"
        try:
            point_size = max(1, min(50, int(instance.properties.get("point_size") or "5")))
        except (ValueError, TypeError):
            point_size = 5
        # Build aligned x, y (dropna for selected cols)
        use_cols = [x_col, y_col]
        if color_by and color_by in df.columns:
            use_cols.append(color_by)
        sub = df[use_cols].dropna()
        if sub.empty:
            x_vals = []
            y_vals = []
            colors = []
        else:
            x_vals = sub[x_col].tolist()
            y_vals = sub[y_col].tolist()
            if color_by and color_by in df.columns:
                c_series = sub[color_by]
                if pd.api.types.is_numeric_dtype(c_series):
                    c_min, c_max = c_series.min(), c_series.max()
                    if c_max > c_min:
                        norm = (c_series - c_min) / (c_max - c_min)
                    else:
                        norm = pd.Series(0.5, index=c_series.index)
                    # Simple colormap: blue -> cyan -> green (hex)
                    def _frac_to_hex(t):
                        t = max(0, min(1, float(t)))
                        r = int(0 * (1 - t) + 0 * t)
                        g = int(120 * (1 - t) + 255 * t)
                        b = int(255 * (1 - t) + 150 * t)
                        return f"#{r:02x}{g:02x}{b:02x}"
                    colors = [_frac_to_hex(norm.iloc[i]) for i in range(len(norm))]
                else:
                    cats = c_series.astype(str).unique().tolist()
                    palette = ["#007acc", "#4ec9b0", "#dcdcaa", "#ce9178", "#c586c0", "#569cd6"]
                    colors = [palette[cats.index(c_series.astype(str).iloc[i]) % len(palette)] for i in range(len(c_series))]
            else:
                colors = [point_color] * len(x_vals)
        payload = inputs.get("dataframe")
        dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
        chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        spec = make_spec(
            plot_type="scatter",
            title=title,
            node_id=instance.node_id,
            x_column=x_col,
            y_column=y_col,
            x=x_vals,
            y=y_vals,
            colors=colors,
            x_label=x_label,
            y_label=y_label,
            point_color=point_color,
            point_size=point_size,
            x_axis_label=x_label,
            y_axis_label=y_label,
            dataset_name=dataset_name,
            chart_date=chart_date,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_feature_distribution(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build feature distribution plot_spec (histogram or box for first selected numeric feature). Phase 6."""
        import json as _json
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Feature Distribution requires dataframe input")
        df: pd.DataFrame = payload["data"]
        features_raw = instance.properties.get("features", "") or "[]"
        try:
            features_parsed = _json.loads(features_raw) if isinstance(features_raw, str) else features_raw
        except _json.JSONDecodeError:
            features_parsed = [str(features_raw).strip()] if str(features_raw).strip() else []
        if not isinstance(features_parsed, list):
            features_parsed = [features_parsed] if features_parsed else []
        # First numeric column from the list
        column = None
        for f in features_parsed:
            col = str(f).strip()
            if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                column = col
                break
        if not column:
            raise ValueError("Feature Distribution requires at least one valid numeric column in Features")
        plot_type = (instance.properties.get("plot_type") or "histogram").strip().lower()
        if plot_type not in ("histogram", "box", "violin"):
            plot_type = "histogram"
        title = (instance.properties.get("title") or "").strip() or f"Distribution: {column}"
        if plot_type == "violin":
            plot_type = "box"
        if plot_type == "histogram":
            try:
                bins = int(instance.properties.get("bins") or "30")
                bins = max(2, min(500, bins))
            except (ValueError, TypeError):
                bins = 30
            series = df[column].dropna()
            if series.empty:
                bin_edges = np.linspace(0, 1, bins + 1)
                counts = np.zeros(bins)
            else:
                counts, bin_edges = np.histogram(series, bins=bins, density=False)
            bar_color = (instance.properties.get("bar_color") or "#007acc").strip()
            if not bar_color.startswith("#"):
                bar_color = "#007acc"
            payload = inputs.get("dataframe")
            dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
            chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
            from .plot_spec import make_spec
            spec = make_spec(
                plot_type="histogram",
                title=title,
                node_id=instance.node_id,
                column=column,
                bins=bins,
                density=False,
                log_scale=False,
                cumulative=False,
                bar_color=bar_color,
                bin_edges=bin_edges.tolist(),
                counts=counts.tolist(),
                x_axis_label=column,
                y_axis_label="Count",
                dataset_name=dataset_name,
                chart_date=chart_date,
            )
        else:
            series = df[column].dropna()
            if series.empty:
                q1 = q2 = q3 = low = high = 0.0
            else:
                q1, q2, q3 = float(series.quantile(0.25)), float(series.quantile(0.5)), float(series.quantile(0.75))
                iqr = q3 - q1
                wl = max(series.min(), q1 - 1.5 * iqr)
                wh = min(series.max(), q3 + 1.5 * iqr)
                low, high = float(wl), float(wh)
            box_color = (instance.properties.get("bar_color") or "#007acc").strip()
            if not box_color.startswith("#"):
                box_color = "#007acc"
            payload = inputs.get("dataframe")
            dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
            chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
            from .plot_spec import make_spec
            spec = make_spec(
                plot_type="box",
                title=title,
                node_id=instance.node_id,
                column=column,
                q1=q1, q2=q2, q3=q3, whisker_low=low, whisker_high=high,
                box_color=box_color,
                x_axis_label="",
                y_axis_label=column,
                dataset_name=dataset_name,
                chart_date=chart_date,
            )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_correlation_heatmap(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build correlation matrix plot_spec from dataframe; output for Chart Renderer (Phase 4)."""
        from .plot_spec import make_spec
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Correlation Heatmap requires dataframe input")
        df: pd.DataFrame = payload["data"]
        numeric = df.select_dtypes(include=[np.number])
        if numeric.empty or len(numeric.columns) < 2:
            raise ValueError("Correlation Heatmap requires at least two numeric columns")
        corr = numeric.corr()
        title = (instance.properties.get("title") or "").strip() or "Correlation Heatmap"
        colormap = (instance.properties.get("colormap") or "RdBu").strip()
        show_values = (instance.properties.get("show_values") or "true").lower() == "true"
        labels = corr.columns.tolist()
        matrix = corr.values.tolist()
        dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
        chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        spec = make_spec(
            plot_type="correlation_heatmap",
            title=title,
            node_id=instance.node_id,
            matrix=matrix,
            labels=labels,
            colormap=colormap,
            show_values=show_values,
            x_axis_label="Features",
            y_axis_label="Features",
            dataset_name=dataset_name,
            chart_date=chart_date,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_box_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build box plot_spec from dataframe column; optional group_by for one box per group."""
        from .plot_spec import make_spec
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Box Plot requires dataframe input")
        df: pd.DataFrame = payload["data"]
        column = (instance.properties.get("column") or "").strip()
        if not column or column not in df.columns:
            raise ValueError("Box Plot requires a valid numeric column selected")
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError("Box Plot column must be numeric")
        group_by = (instance.properties.get("group_by") or "").strip()
        title = (instance.properties.get("title") or "").strip() or (f"Box: {column} by {group_by}" if group_by else f"Box: {column}")
        box_color = (instance.properties.get("box_color") or "#4ec9b0").strip()
        if not box_color.startswith("#"):
            box_color = "#4ec9b0"

        if not group_by or group_by not in df.columns:
            # Single box: no grouping
            series = df[column].dropna()
            if series.empty:
                q1 = q2 = q3 = low = high = 0.0
            else:
                q1, q2, q3 = float(series.quantile(0.25)), float(series.quantile(0.5)), float(series.quantile(0.75))
                iqr = q3 - q1
                whisker_low = max(series.min(), q1 - 1.5 * iqr)
                whisker_high = min(series.max(), q3 + 1.5 * iqr)
                low, high = float(whisker_low), float(whisker_high)
            dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
            chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
            spec = make_spec(
                plot_type="box",
                title=title,
                node_id=instance.node_id,
                column=column,
                q1=q1, q2=q2, q3=q3, whisker_low=low, whisker_high=high,
                box_color=box_color,
                x_axis_label="",
                y_axis_label=column,
                dataset_name=dataset_name,
                chart_date=chart_date,
            )
            return NodeExecutionResult(outputs={"graph_output": spec})

        # Grouped: one box per group
        groups = []
        for label, sub in df.groupby(group_by, sort=False):
            series = sub[column].dropna()
            if series.empty:
                groups.append({"label": str(label), "q1": 0.0, "q2": 0.0, "q3": 0.0, "whisker_low": 0.0, "whisker_high": 0.0})
            else:
                q1, q2, q3 = float(series.quantile(0.25)), float(series.quantile(0.5)), float(series.quantile(0.75))
                iqr = q3 - q1
                wl = max(series.min(), q1 - 1.5 * iqr)
                wh = min(series.max(), q3 + 1.5 * iqr)
                groups.append({"label": str(label), "q1": q1, "q2": q2, "q3": q3, "whisker_low": float(wl), "whisker_high": float(wh)})
        dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
        chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        spec = make_spec(
            plot_type="box",
            title=title,
            node_id=instance.node_id,
            column=column,
            group_by=group_by,
            groups=groups,
            box_color=box_color,
            x_axis_label=group_by,
            y_axis_label=column,
            dataset_name=dataset_name,
            chart_date=chart_date,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    def _exec_line_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Build line plot_spec from dataframe (x, y; optional series_by for multiple lines). Phase 5."""
        from .plot_spec import make_spec
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Line Plot requires dataframe input")
        df: pd.DataFrame = payload["data"]
        x_col = (instance.properties.get("x_column") or "").strip()
        y_col = (instance.properties.get("y_column") or "").strip()
        if not x_col or x_col not in df.columns:
            raise ValueError("Line Plot requires a valid X column selected")
        if not y_col or y_col not in df.columns:
            raise ValueError("Line Plot requires a valid Y column selected")
        series_by = (instance.properties.get("series_by") or "").strip()
        title = (instance.properties.get("title") or "").strip() or f"Line: {y_col} vs {x_col}"
        x_label = (instance.properties.get("x_label") or "").strip() or x_col
        y_label = (instance.properties.get("y_label") or "").strip() or y_col
        line_color = (instance.properties.get("line_color") or "#007acc").strip()
        if not line_color.startswith("#"):
            line_color = "#007acc"
        try:
            line_width = max(1, min(10, int(instance.properties.get("line_width") or "2")))
        except (ValueError, TypeError):
            line_width = 2

        payload = inputs.get("dataframe")
        dataset_name = (payload.get("dataset_name") or "") if isinstance(payload, dict) else ""
        chart_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        if not series_by or series_by not in df.columns:
            sub = df[[x_col, y_col]].dropna()
            if sub.empty:
                spec = make_spec(
                    plot_type="line",
                    title=title,
                    node_id=instance.node_id,
                    x_column=x_col,
                    y_column=y_col,
                    x_label=x_label,
                    y_label=y_label,
                    x=[], y=[],
                    line_color=line_color,
                    line_width=line_width,
                    x_axis_label=x_label,
                    y_axis_label=y_label,
                    dataset_name=dataset_name,
                    chart_date=chart_date,
                )
            else:
                sub = sub.sort_values(x_col)
                spec = make_spec(
                    plot_type="line",
                    title=title,
                    node_id=instance.node_id,
                    x_column=x_col,
                    y_column=y_col,
                    x_label=x_label,
                    y_label=y_label,
                    x=sub[x_col].tolist(),
                    y=sub[y_col].tolist(),
                    line_color=line_color,
                    line_width=line_width,
                    x_axis_label=x_label,
                    y_axis_label=y_label,
                    dataset_name=dataset_name,
                    chart_date=chart_date,
                )
            return NodeExecutionResult(outputs={"graph_output": spec})

        series_list = []
        for label, grp in df.groupby(series_by, sort=False):
            sub = grp[[x_col, y_col]].dropna().sort_values(x_col)
            series_list.append({
                "label": str(label),
                "x": sub[x_col].tolist(),
                "y": sub[y_col].tolist(),
            })
        spec = make_spec(
            plot_type="line",
            title=title,
            node_id=instance.node_id,
            x_column=x_col,
            y_column=y_col,
            series_by=series_by,
            x_label=x_label,
            y_label=y_label,
            series=series_list,
            line_color=line_color,
            line_width=line_width,
            x_axis_label=x_label,
            y_axis_label=y_label,
            dataset_name=dataset_name,
            chart_date=chart_date,
        )
        return NodeExecutionResult(outputs={"graph_output": spec})

    # Variable operation methods --------------------------------------------------

    def _exec_get_variable(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Get a variable value from the variable store."""
        variable_name = instance.properties.get("variable_name", "")
        if not variable_name:
            raise ValueError("Get Variable node requires a variable name")
        
        if not self.variable_store.has(variable_name):
            default_value_str = instance.properties.get("default_value", "")
            # Try to parse default value based on type
            default_value = None
            if default_value_str:
                try:
                    # Try to parse as number first
                    if '.' in default_value_str:
                        default_value = float(default_value_str)
                    else:
                        default_value = int(default_value_str)
                except ValueError:
                    # Use as string
                    default_value = default_value_str
            
            value = self.variable_store.get(variable_name, default_value)
        else:
            value = self.variable_store.get(variable_name)
        
        return NodeExecutionResult(outputs={"value": value})

    def _exec_set_variable(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Set a variable value in the variable store."""
        variable_name = instance.properties.get("variable_name", "")
        if not variable_name:
            raise ValueError("Set Variable node requires a variable name")
        
        # Get value from input port
        value = inputs.get("value")
        if value is None:
            raise ValueError("Set Variable node requires a value input")
        
        # Store in variable store
        self.variable_store.set(variable_name, value)
        
        # Pass through the value
        return NodeExecutionResult(outputs={"value": value})

    def _exec_increment_variable(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Increment a numeric variable in the variable store."""
        variable_name = instance.properties.get("variable_name", "")
        if not variable_name:
            raise ValueError("Increment Variable node requires a variable name")
        
        increment_amount_str = instance.properties.get("increment", "1")
        try:
            increment_amount = float(increment_amount_str)
        except (ValueError, TypeError):
            increment_amount = 1.0
        
        # Get current value (default to 0 if not set)
        current_value = self.variable_store.get(variable_name, 0)
        
        # Ensure it's numeric
        try:
            current_value = float(current_value)
        except (ValueError, TypeError):
            raise ValueError(f"Cannot increment variable '{variable_name}': current value is not numeric")
        
        # Increment and store
        new_value = current_value + increment_amount
        self.variable_store.set(variable_name, new_value)
        
        return NodeExecutionResult(outputs={"value": new_value})

    def _exec_python_code(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute custom Python code in a restricted context with dynamic inputs/outputs/parameters."""
        import json
        from .node_sdk.code_parser import parse_code_annotations
        
        code = instance.properties.get("code", "")
        if not code or not code.strip():
            raise ValueError("Python Code node requires code to execute")
        
        # Check if code uses SDK syntax (class/function-based)
        # SDK syntax code should be compiled and executed via SDK runtime
        parsed = parse_code_annotations(code)
        if parsed.get("is_function_based"):
            # SDK syntax detected - compile and execute via SDK runtime
            return self._exec_sdk_syntax_code(instance, inputs, code, parsed)

        # Build safe builtins - preserve original builtins to avoid breaking Qt internals
        # Copy essential internal functions from original builtins
        import builtins
        
        # Start with a copy of the original builtins dict to preserve all internal functions
        # This ensures Qt's __orig_import__ and other internal functions are available
        safe_builtins = dict(builtins.__dict__)
        
        # Remove dangerous functions that we don't want users to access
        dangerous_functions = {
            'open', 'file', 'input', 'raw_input', 'execfile', 'reload',
            '__import__', 'compile', 'eval', 'exec', 'exit', 'quit',
            'help', 'license', 'credits', 'copyright',
        }
        for func in dangerous_functions:
            safe_builtins.pop(func, None)
        
        # Add a restricted __import__ that only allows safe modules
        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            """Safe import that only allows specific modules."""
            allowed_modules = {
                'numpy', 'np', 'pandas', 'pd', 'sklearn', 'scipy',
                'math', 'random', 'collections', 'itertools', 'functools',
                'ml_builder',  # Allow ml_builder for SDK node imports
            }
            
            # Allow ml_builder.core.node_sdk imports (for SDK syntax)
            # Also allow ml_builder.core and submodules needed for SDK
            if (name == 'ml_builder.core.node_sdk' or 
                name.startswith('ml_builder.core.node_sdk.') or
                name.startswith('ml_builder.core.')):
                return builtins.__import__(name, globals, locals, fromlist, level)
            
            if name in allowed_modules:
                return builtins.__import__(name, globals, locals, fromlist, level)
            
            if '.' in name:
                base_module = name.split('.')[0]
                if base_module in allowed_modules:
                    return builtins.__import__(name, globals, locals, fromlist, level)
            
            raise ImportError(f"Import of '{name}' is not allowed for security reasons")
        
        safe_builtins['__import__'] = safe_import

        # Build local context with all inputs
        local_ctx: Dict[str, Any] = {
            "np": np,
            "pd": pd,
            "variables": self.variable_store,
            "inputs": inputs,
            "result": None,
        }
        
        # Process all dynamic inputs (extract dataframes from payloads)
        for input_name, input_value in inputs.items():
            if isinstance(input_value, dict) and "data" in input_value:
                # It's a dataframe payload - extract the data
                df = input_value.get("data")
                if df is not None and hasattr(df, 'copy'):
                    local_ctx[input_name] = df.copy()
                else:
                    local_ctx[input_name] = df
            else:
                local_ctx[input_name] = input_value
        
        # Legacy support: also set 'df' if 'dataframe' is provided
        if "dataframe" in inputs:
            payload = inputs["dataframe"]
            df_data = payload.get("data") if isinstance(payload, dict) else payload
            if df_data is not None and hasattr(df_data, 'copy'):
                local_ctx["df"] = df_data.copy()
            else:
                local_ctx["df"] = df_data
        elif "df" in inputs:
            payload = inputs["df"]
            df_data = payload.get("data") if isinstance(payload, dict) else payload
            if df_data is not None and hasattr(df_data, 'copy'):
                local_ctx["df"] = df_data.copy()
            else:
                local_ctx["df"] = df_data
        
        # Load parsed parameters from properties and add to context
        parsed_params = instance.properties.get("_parsed_parameters", "")
        if parsed_params:
            try:
                parameters = json.loads(parsed_params)
                for param in parameters:
                    param_name = param["name"]
                    param_type = param.get("type", "slider")
                    
                    # Get value from properties (set by UI), fallback to default
                    raw_value = instance.properties.get(param_name)
                    
                    if param_type == "slider":
                        default = param.get("default", 0)
                        if raw_value is not None:
                            try:
                                local_ctx[param_name] = float(raw_value)
                                # Convert to int if step >= 1
                                if param.get("step", 1) >= 1 and local_ctx[param_name] == int(local_ctx[param_name]):
                                    local_ctx[param_name] = int(local_ctx[param_name])
                            except (ValueError, TypeError):
                                local_ctx[param_name] = default
                        else:
                            local_ctx[param_name] = default
                    elif param_type == "checkbox":
                        default = param.get("default", False)
                        if raw_value is not None:
                            local_ctx[param_name] = str(raw_value).lower() == "true"
                        else:
                            local_ctx[param_name] = default
                    elif param_type == "dropdown":
                        default = param.get("default", "")
                        local_ctx[param_name] = raw_value if raw_value is not None else default
                    else:
                        local_ctx[param_name] = raw_value
            except (json.JSONDecodeError, KeyError):
                pass
        
        # Add common ML libraries to context for direct use
        try:
            import sklearn
            local_ctx["sklearn"] = sklearn
        except ImportError:
            pass
        
        try:
            import scipy
            local_ctx["scipy"] = scipy
        except ImportError:
            pass

        try:
            # Execute the code with restricted builtins
            # Use a custom globals dict that doesn't completely break Qt internals
            exec_globals = {
                "__builtins__": safe_builtins,
                "__name__": "__main__",
                "__doc__": None,
            }
            exec(code, exec_globals, local_ctx)
        except Exception as exc:
            raise ValueError(f"Error executing Python code: {exc}") from exc

        # Build outputs based on parsed output definitions
        outputs: Dict[str, Any] = {}
        
        # Collect inherited metadata from any input payload for passthrough
        inherited_metadata = {}
        for input_value in inputs.values():
            if isinstance(input_value, dict) and "data" in input_value:
                inherited_metadata = {
                    "target": input_value.get("target"),
                    "problem_type": input_value.get("problem_type"),
                    "dataset_id": input_value.get("dataset_id"),
                    "dataset_name": input_value.get("dataset_name"),
                    "raw_schema": input_value.get("raw_schema"),
                    "preprocessors": input_value.get("preprocessors", []),
                }
                break
        
        parsed_outputs = instance.properties.get("_parsed_outputs", "")
        if parsed_outputs:
            try:
                output_defs = json.loads(parsed_outputs)
                for output_def in output_defs:
                    output_name = output_def["name"]
                    output_type = output_def.get("type", "any")
                    
                    # Get value from local context
                    value = local_ctx.get(output_name)
                    
                    # Wrap dataframe outputs in payload structure with inherited metadata
                    if output_type == "dataframe" and value is not None:
                        outputs[output_name] = {
                            "data": value,
                            **inherited_metadata,
                        }
                    elif output_type == "any" and hasattr(value, "iloc") and hasattr(value, "columns"):
                        # Looks like a DataFrame - wrap it
                        outputs[output_name] = {
                            "data": value,
                            **inherited_metadata,
                        }
                    else:
                        outputs[output_name] = value
            except (json.JSONDecodeError, KeyError):
                pass
        
        # Fallback: use legacy outputs if no parsed outputs
        if not outputs:
            # Legacy behavior
            output_df = local_ctx.get("df")
            result = local_ctx.get("result")
            
            # Check for 'dataframe' in inputs for payload structure
            payload = inputs.get("dataframe")
            if isinstance(payload, dict):
                updated_payload = payload.copy()
                updated_payload["data"] = output_df
                outputs["dataframe"] = updated_payload
            else:
                # Wrap with inherited metadata even in legacy mode
                if output_df is not None and hasattr(output_df, "iloc"):
                    outputs["dataframe"] = {"data": output_df, **inherited_metadata}
                else:
                    outputs["dataframe"] = output_df
            
            outputs["result"] = result

        return NodeExecutionResult(outputs=outputs)

    def _exec_sdk_syntax_code(
        self, 
        instance: NodeInstance, 
        inputs: Dict[str, Any], 
        code: str, 
        parsed: Dict[str, Any]
    ) -> NodeExecutionResult:
        """Execute SDK syntax code by dynamically compiling and running it.
        
        This method handles class-based and function-based SDK syntax in python_code nodes,
        compiling them on-the-fly and executing via the SDK runtime.
        """
        import uuid
        from .node_sdk.code_to_node import analyze_code_to_node
        from .node_sdk.converter import sdk_node_to_definition
        from .node_sdk.runtime import execute_sdk_node
        from .node_sdk.base import Node
        import importlib.util
        
        try:
            # Generate the SDK node class code
            class_code, metadata = analyze_code_to_node(code)
            
            # Create a unique module to compile the class into
            module_name = f"_dynamic_sdk_node_{uuid.uuid4().hex[:8]}"
            spec = importlib.util.spec_from_loader(module_name, loader=None)
            module = importlib.util.module_from_spec(spec)
            
            # Execute the generated class code in the module namespace
            exec(class_code, module.__dict__)
            
            # Find the Node subclass in the compiled module
            node_class = None
            for name in dir(module):
                obj = getattr(module, name)
                if isinstance(obj, type) and issubclass(obj, Node) and obj is not Node:
                    node_class = obj
                    break
            
            if node_class is None:
                raise ValueError("Could not find Node class in compiled code")
            
            # Convert to NodeDefinition (this attaches _sdk_class and _sdk_metadata)
            temp_definition = sdk_node_to_definition(node_class)
            
            # Create a temporary NodeInstance with the SDK definition
            temp_instance = NodeInstance(
                node_id=instance.node_id,
                definition=temp_definition,
                properties=dict(instance.properties),
                position=instance.position,
            )
            
            # Execute via SDK runtime
            success, outputs, error_msg = execute_sdk_node(temp_instance, inputs)
            
            if not success:
                raise ValueError(error_msg or "SDK node execution failed")
            
            return NodeExecutionResult(outputs=outputs or {})
            
        except Exception as e:
            raise ValueError(f"Error executing SDK code: {str(e)}") from e

    # Filter Rows method --------------------------------------------------

    def _exec_filter_rows(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Filter dataframe rows based on a condition expression."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Filter Rows requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        condition_expr = instance.properties.get("condition", "")
        filter_column = instance.properties.get("filter_column", "")
        filter_operator = instance.properties.get("filter_operator", "")
        filter_value = instance.properties.get("filter_value", "")
        
        # Prefer simple filter if all components are provided
        if filter_column and filter_operator and filter_value:
            try:
                col = df[filter_column]
                
                if filter_operator == "contains":
                    # String contains
                    filtered_df = df[col.astype(str).str.contains(filter_value, na=False)]
                elif filter_operator == "isin":
                    # Value in list
                    values = [v.strip() for v in filter_value.split(",")]
                    filtered_df = df[col.isin(values)]
                elif filter_operator == "not_in":
                    # Value not in list
                    values = [v.strip() for v in filter_value.split(",")]
                    filtered_df = df[~col.isin(values)]
                else:
                    # Try to convert value to appropriate type
                    try:
                        # Try numeric first
                        num_val = float(filter_value)
                        if filter_operator == ">":
                            filtered_df = df[col > num_val]
                        elif filter_operator == "<":
                            filtered_df = df[col < num_val]
                        elif filter_operator == ">=":
                            filtered_df = df[col >= num_val]
                        elif filter_operator == "<=":
                            filtered_df = df[col <= num_val]
                        elif filter_operator == "==":
                            filtered_df = df[col == num_val]
                        elif filter_operator == "!=":
                            filtered_df = df[col != num_val]
                        else:
                            raise ValueError(f"Unsupported operator: {filter_operator}")
                    except ValueError:
                        # Treat as string
                        if filter_operator == ">":
                            filtered_df = df[col.astype(str) > filter_value]
                        elif filter_operator == "<":
                            filtered_df = df[col.astype(str) < filter_value]
                        elif filter_operator == ">=":
                            filtered_df = df[col.astype(str) >= filter_value]
                        elif filter_operator == "<=":
                            filtered_df = df[col.astype(str) <= filter_value]
                        elif filter_operator == "==":
                            filtered_df = df[col.astype(str) == filter_value]
                        elif filter_operator == "!=":
                            filtered_df = df[col.astype(str) != filter_value]
                        else:
                            raise ValueError(f"Unsupported operator: {filter_operator}")
                
            except Exception as e:
                raise ValueError(f"Error filtering rows: {e}")
        elif condition_expr and condition_expr.strip():
            # Use expression evaluator for custom expressions
            try:
                def evaluate_row_condition(row: pd.Series) -> bool:
                    row_dict = row.to_dict()
                    variables = {**row_dict}
                    try:
                        result = self.expression_evaluator.evaluate(condition_expr, variables)
                        return bool(result)
                    except Exception:
                        return False
                
                mask = df.apply(evaluate_row_condition, axis=1)
                filtered_df = df[mask].copy()
            except Exception as e:
                raise ValueError(f"Error filtering rows with condition '{condition_expr}': {e}")
        else:
            raise ValueError("Filter Rows requires either filter components (column, operator, value) or a condition expression")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": filtered_df,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    # Branch method --------------------------------------------------

    def _exec_branch(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute branch node - routes data based on condition. Condition can be a boolean, any value (truthy/falsy), or an expression string (e.g. from Derived Expression node)."""
        condition = inputs.get("condition")
        
        # If condition not provided via port, try to evaluate from expression property
        if condition is None:
            condition_expr = instance.properties.get("condition", "")
            if condition_expr:
                try:
                    variables: Dict[str, Any] = {}
                    if inputs:
                        variables.update(inputs)
                    condition = self.expression_evaluator.evaluate(condition_expr, variables)
                except Exception as e:
                    raise ValueError(f"Error evaluating branch condition '{condition_expr}': {e}")
            else:
                raise ValueError("Branch node requires a condition input (e.g. from Derived Expression) or condition expression")
        # If condition is an expression string (e.g. from Derived Expression node), evaluate it
        elif isinstance(condition, str) and condition.strip():
            try:
                variables: Dict[str, Any] = {}
                if inputs:
                    variables.update(inputs)
                condition = self.expression_evaluator.evaluate(condition, variables)
            except Exception as e:
                raise ValueError(f"Error evaluating branch condition from expression '{condition}': {e}")
        
        condition_bool = bool(condition)
        
        # Get optional data to pass through
        data = inputs.get("data")
        
        # Output on the appropriate path
        if condition_bool:
            return NodeExecutionResult(outputs={"true": data})
        else:
            return NodeExecutionResult(outputs={"false": data})

    # For Loop method --------------------------------------------------

    def _exec_for_loop(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """
        Execute For Loop node - iterates over input.
        
        Note: Full nested execution (executing loop body multiple times) requires
        execution model changes. This basic version outputs the first item.
        Enhanced version will support full iteration with nested execution.
        """
        iterator = inputs.get("iterator")
        if iterator is None:
            raise ValueError("For Loop requires an iterator input")
        
        loop_var_name = instance.properties.get("loop_variable", "item")
        
        # Handle different iterator types
        items = []
        if isinstance(iterator, pd.DataFrame):
            # Iterate over DataFrame rows
            items = [row for _, row in iterator.iterrows()]
        elif isinstance(iterator, (list, tuple)):
            items = list(iterator)
        elif hasattr(iterator, "__iter__"):
            items = list(iterator)
        else:
            # Single item
            items = [iterator]
        
        if not items:
            raise ValueError("Iterator is empty")
        
        # For basic implementation, output first item
        # Full iteration with nested execution will be added in future enhancement
        current_item = items[0]
        index = 0
        
        # Store loop variable in variable store
        self.variable_store.set(loop_var_name, current_item)
        self.variable_store.set(f"{loop_var_name}_index", index)
        
        # Output current item and index
        return NodeExecutionResult(outputs={
            "current_item": current_item,
            "index": index,
        })

    # Phase 2: Data Transformation Methods -----------------------------------------

    def _exec_select_columns(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Select specific columns from dataframe."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Select Columns requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        target_col = payload.get("target")
        columns_str = instance.properties.get("columns", "").strip()
        
        # Parse columns - support both JSON array and comma-separated formats
        columns = []
        if columns_str:
            # Try JSON first
            if columns_str.startswith("["):
                try:
                    columns = json.loads(columns_str)
                    if not isinstance(columns, list):
                        columns = []
                except json.JSONDecodeError:
                    columns = []
            # Fall back to comma-separated
            if not columns:
                columns = [col.strip() for col in columns_str.split(",") if col.strip()]
        
        if not columns:
            # If no columns specified, return all columns
            selected_df = df.copy()
        else:
            # Only keep columns that exist
            existing_cols = [col for col in columns if col in df.columns]
            # Always include target column if it exists
            if target_col and target_col in df.columns and target_col not in existing_cols:
                existing_cols.append(target_col)
            if existing_cols:
                selected_df = df[existing_cols].copy()
            else:
                selected_df = df.copy()
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": selected_df,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_drop_columns(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Drop columns from dataframe."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Drop Columns requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        columns_str = instance.properties.get("columns", "").strip()
        
        # Parse columns - support both JSON array and comma-separated formats
        columns = []
        if columns_str:
            # Try JSON first
            if columns_str.startswith("["):
                try:
                    columns = json.loads(columns_str)
                    if not isinstance(columns, list):
                        columns = []
                except json.JSONDecodeError:
                    columns = []
            # Fall back to comma-separated
            if not columns:
                columns = [col.strip() for col in columns_str.split(",") if col.strip()]
        
        if columns:
            # Only drop columns that exist (ignore missing)
            existing_cols = [col for col in columns if col in df.columns]
            if existing_cols:
                df = df.drop(columns=existing_cols, errors="ignore")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_group_by(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Tag a dataframe with group-by columns for downstream Aggregate.

        Unlike the old implementation that collapsed to counts, this now
        passes the **original dataframe through** with '_group_by_columns'
        metadata.  This way:
        - Downstream column selectors (in Aggregate) see ALL columns
        - The Aggregate node performs the actual groupby + agg
        """
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Group By requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        
        group_by_cols_json = instance.properties.get("group_by_columns", "[]")
        try:
            group_by_cols = json.loads(group_by_cols_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in Group By group_by_columns: {e}")
        
        if not isinstance(group_by_cols, list):
            raise ValueError("group_by_columns must be a list")
        if not group_by_cols:
            raise ValueError("Group By requires at least one column to group by")
        
        missing_cols = [col for col in group_by_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Group by columns not found: {missing_cols}")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,  # Pass original data through
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                    # Metadata for downstream Aggregate node
                    "_group_by_columns": group_by_cols,
                }
            }
        )

    def _exec_aggregate(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Aggregate a specific column, optionally per group.

        When the upstream node is Group By, the payload carries
        '_group_by_columns' metadata.  The incoming 'data' is the full
        original dataframe (Group By passes it through), so the column
        selector sees all columns.
        """
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Aggregate requires dataframe input")
        
        df: pd.DataFrame = payload["data"]
        method = (instance.properties.get("method") or "mean").strip().lower()
        target_col = (instance.properties.get("target_column") or "").strip()
        output_name = (instance.properties.get("output_column_name") or "").strip()

        # --- Resolve target column ---
        if not target_col:
            raise ValueError("Aggregate requires a Target / Value Column to be selected.")

        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        # Detect group-by metadata injected by Group By node
        group_cols: list = list(payload.get("_group_by_columns") or [])

        # Remove target column from group cols to avoid duplicate column errors.
        # You can't group by and aggregate the same column simultaneously.
        group_cols = [c for c in group_cols if c != target_col]

        # Build the output column name
        # Default: keep the original column name so downstream nodes
        # (scatter plot, line plot, etc.) that reference it still work.
        if not output_name:
            output_name = target_col

        # --- Perform aggregation ---
        agg_map = {
            "mean": "mean",
            "sum": "sum",
            "count": "count",
            "min": "min",
            "max": "max",
            "std": "std",
            "median": "median",
        }
        pandas_method = agg_map.get(method)
        if pandas_method is None:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        if group_cols:
            # Per-group aggregation
            missing = [c for c in group_cols if c not in df.columns]
            if missing:
                raise ValueError(f"Group-by columns not found in data: {missing}")
            result_df = (
                df.groupby(group_cols, sort=True)[target_col]
                .agg(pandas_method)
                .reset_index()
                .rename(columns={target_col: output_name})
            )
        else:
            # Whole-column aggregation → single-row result
            series = df[target_col]
            agg_value = getattr(series, pandas_method)()
            result_df = pd.DataFrame({output_name: [agg_value]})

        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": result_df,
                    "target": None,
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_create_column(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Create a new column using an expression."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Create Column requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        column_name = instance.properties.get("column_name", "")
        # Expression is expected from a Derived Expression node; fall back to property for backward compatibility
        expression = inputs.get("expression") or instance.properties.get("expression", "")
        
        column_name = column_name.strip() if column_name else ""
        
        if not column_name:
            raise ValueError("Create Column requires a column name")
        
        # Enforce safe column naming conventions
        # - Not empty (already checked)
        # - Must start with a letter
        # - Only letters, digits, and underscores
        # - Must not start with reserved prefix "_column"
        if column_name.startswith("_column"):
            raise ValueError("Create Column: column name must not start with '_column'")
        if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", column_name):
            raise ValueError(
                "Create Column: invalid column name. "
                "It must start with a letter and contain only letters, digits, and underscores."
            )
        
        if not expression or not str(expression).strip():
            raise ValueError("Create Column requires an expression (connect a Derived Expression node)")
        
        if column_name in df.columns:
            overwrite = instance.properties.get("overwrite", "false").lower() == "true"
            if not overwrite:
                raise ValueError(f"Column '{column_name}' already exists. Set 'overwrite' to true to replace it")
        
        # Precompute row-wise functions: cumulative_avg(col), cumulative_sum(col), row_number()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        precomputed_cum_avg = {col: df[col].expanding().mean() for col in numeric_cols}
        precomputed_cum_sum = {col: df[col].cumsum() for col in numeric_cols}
        n_rows = len(df)
        
        def evaluate_for_row(i: int) -> Any:
            row = df.iloc[i]
            row_dict = row.to_dict()
            variables = {**row_dict}
            for col in df.columns:
                if col not in variables:
                    variables[col] = row[col]
            # Inject row-dependent functions (take column name, return value for this row)
            variables["row_number"] = i + 1
            variables["cumulative_avg"] = lambda c: (
                precomputed_cum_avg[c].iloc[i] if c in precomputed_cum_avg else float("nan")
            )
            variables["cumulative_sum"] = lambda c: (
                precomputed_cum_sum[c].iloc[i] if c in precomputed_cum_sum else float("nan")
            )
            return self.expression_evaluator.evaluate(expression, variables)
            
        try:
            new_column = pd.Series(
                [evaluate_for_row(i) for i in range(n_rows)],
                index=df.index,
            )
            df[column_name] = new_column
        except Exception as e:
            raise ValueError(f"Error evaluating expression '{expression}': {e}")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_derived_expression(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Pass-through node that emits the user-defined expression string."""
        expression = instance.properties.get("expression", "")
        if not expression or not str(expression).strip():
            raise ValueError("Derived Expression requires a non-empty expression")
        return NodeExecutionResult(outputs={"expression": str(expression)})

    def _exec_rename_columns(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Rename columns in dataframe."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Rename Columns requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        rename_mapping_json = instance.properties.get("rename_mapping", "{}")
        
        try:
            rename_mapping = json.loads(rename_mapping_json)
        except json.JSONDecodeError:
            raise ValueError("Rename Columns: 'rename_mapping' must be a valid JSON object mapping old names to new names")
        
        if not isinstance(rename_mapping, dict):
            raise ValueError("rename_mapping must be a dictionary")
        
        target_col = payload.get("target")
        if rename_mapping:
            # Validate old column names exist
            missing_cols = [old_name for old_name in rename_mapping.keys() if old_name not in df.columns]
            if missing_cols:
                raise ValueError(f"Columns to rename not found: {missing_cols}")
            
            df = df.rename(columns=rename_mapping)
            
            # Update target column name if it was renamed
            if target_col and target_col in rename_mapping:
                target_col = rename_mapping[target_col]
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": target_col,
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_sort(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Sort dataframe by columns."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Sort requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        sort_columns_json = instance.properties.get("sort_columns", "[]")
        ascending_str = instance.properties.get("ascending", "true")
        
        try:
            sort_columns = json.loads(sort_columns_json)
        except json.JSONDecodeError:
            raise ValueError("Sort: 'sort_columns' must be a valid JSON array of column names")
        
        if not isinstance(sort_columns, list):
            raise ValueError("sort_columns must be a list")
        
        ascending = ascending_str.lower() == "true"
        
        if sort_columns:
            # Validate columns exist
            missing_cols = [col for col in sort_columns if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Sort columns not found: {missing_cols}")
            
            df = df.sort_values(by=sort_columns, ascending=ascending).reset_index(drop=True)
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_join_merge(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Join or merge two dataframes."""
        payload1 = inputs.get("dataframe1")
        payload2 = inputs.get("dataframe2")
        
        if payload1 is None or payload2 is None:
            raise ValueError("Join/Merge requires both dataframe1 and dataframe2 inputs")
        
        df1: pd.DataFrame = payload1["data"].copy()
        df2: pd.DataFrame = payload2["data"].copy()
        
        join_type = instance.properties.get("join_type", "inner")
        left_on = instance.properties.get("left_on", "")
        right_on = instance.properties.get("right_on", "")
        on = instance.properties.get("on", "")  # Common key
        
        # Determine join keys
        if on:
            left_on = right_on = on
        elif not left_on or not right_on:
            raise ValueError("Join/Merge requires either 'on' (common key) or both 'left_on' and 'right_on'")
        
        # Validate join keys exist
        if left_on not in df1.columns:
            raise ValueError(f"Left join key '{left_on}' not found in dataframe1")
        if right_on not in df2.columns:
            raise ValueError(f"Right join key '{right_on}' not found in dataframe2")
        
        # Perform merge
        try:
            merged_df = pd.merge(
                df1, df2,
                left_on=left_on,
                right_on=right_on,
                how=join_type,
                suffixes=('_left', '_right')
            )
        except Exception as e:
            raise ValueError(f"Error merging dataframes: {e}")
        
        # Use metadata from first dataframe (or combine intelligently)
        result_target = payload1.get("target") or payload2.get("target")
        result_problem_type = payload1.get("problem_type") or payload2.get("problem_type")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": merged_df,
                    "target": result_target,
                    "problem_type": result_problem_type,
                    "dataset_id": payload1.get("dataset_id"),
                    "dataset_name": f"{payload1.get('dataset_name', 'Dataset1')}_merged_{payload2.get('dataset_name', 'Dataset2')}",
                    "raw_schema": payload1.get("raw_schema", []),
                    "preprocessors": payload1.get("preprocessors", []),
                }
            }
        )

    def _exec_pivot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Pivot/reshaps dataframe."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Pivot requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        
        index = instance.properties.get("index", "")
        columns = instance.properties.get("columns", "")
        values = instance.properties.get("values", "")
        aggfunc_str = instance.properties.get("aggfunc", "mean")
        
        if not index or not columns:
            raise ValueError("Pivot requires both 'index' and 'columns' properties")
        
        # Validate columns exist
        if index not in df.columns:
            raise ValueError(f"Index column '{index}' not found")
        if columns not in df.columns:
            raise ValueError(f"Columns column '{columns}' not found")
        if values and values not in df.columns:
            raise ValueError(f"Values column '{values}' not found")
        
        # Determine aggregation function
        aggfunc_map = {
            "mean": "mean",
            "sum": "sum",
            "count": "count",
            "min": "min",
            "max": "max",
            "first": "first",
            "last": "last",
        }
        aggfunc = aggfunc_map.get(aggfunc_str.lower(), "mean")
        
        try:
            if values:
                pivoted_df = df.pivot_table(
                    index=index,
                    columns=columns,
                    values=values,
                    aggfunc=aggfunc,
                    fill_value=None
                ).reset_index()
            else:
                # Pivot without values (just reshape)
                pivoted_df = df.pivot(index=index, columns=columns).reset_index()
            
        except Exception as e:
            raise ValueError(f"Error pivoting dataframe: {e}")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": pivoted_df,
                    "target": None,  # Pivoted data typically loses target
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    # Phase 3: Advanced ML Operations Methods -------------------------------------

    def _exec_grid_search(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Perform grid search hyperparameter tuning."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Grid Search requires train/test data")
        
        # Get model type and parameter grid
        model_type = instance.properties.get("model_type", "random_forest")
        param_grid_json = instance.properties.get("param_grid", "{}")
        cv_folds = int(instance.properties.get("cv_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy")  # or 'r2', 'f1', etc.
        
        try:
            param_grid = json.loads(param_grid_json)
        except json.JSONDecodeError:
            raise ValueError("Grid Search: 'param_grid' must be a valid JSON object")
        
        if not isinstance(param_grid, dict):
            raise ValueError("param_grid must be a dictionary")
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        # Get base model
        base_model = self._create_base_model(model_type, problem_type, {})
        
        # Perform grid search
        try:
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1,
                verbose=0
            )
            
            X_train = train_payload["X"]
            y_train = train_payload["y"]
            
            grid_search.fit(X_train, y_train)
            
            # Get best model and parameters
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
            # Predict on test set
            X_test = test_payload["X"]
            y_test = test_payload["y"]
            predictions = best_model.predict(X_test)
            
        except Exception as e:
            raise ValueError(f"Grid Search failed: {e}")
        
        model_payload = {
            "estimator": best_model,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns", []),
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": f"GridSearch_{model_type}",
            "best_params": best_params,
            "best_cv_score": float(best_score),
            "grid_search_results": {
                "mean_test_scores": [float(x) for x in grid_search.cv_results_['mean_test_score']],
                "params": grid_search.cv_results_['params'],
            }
        }
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_random_search(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Perform random search hyperparameter tuning."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Random Search requires train/test data")
        
        # Get model type and parameter distributions
        model_type = instance.properties.get("model_type", "random_forest")
        param_distributions_json = instance.properties.get("param_distributions", "{}")
        n_iter = int(instance.properties.get("n_iter", "10"))
        cv_folds = int(instance.properties.get("cv_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy")
        random_state = int(instance.properties.get("random_state", "42"))
        
        try:
            param_distributions = json.loads(param_distributions_json)
        except json.JSONDecodeError:
            raise ValueError("Random Search: 'param_distributions' must be a valid JSON object")
        
        if not isinstance(param_distributions, dict):
            raise ValueError("param_distributions must be a dictionary")
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        # Get base model
        base_model = self._create_base_model(model_type, problem_type, {})
        
        # Perform random search
        try:
            random_search = RandomizedSearchCV(
                base_model,
                param_distributions,
                n_iter=n_iter,
                cv=cv_folds,
                scoring=scoring,
                random_state=random_state,
                n_jobs=-1,
                verbose=0
            )
            
            X_train = train_payload["X"]
            y_train = train_payload["y"]
            
            random_search.fit(X_train, y_train)
            
            # Get best model and parameters
            best_model = random_search.best_estimator_
            best_params = random_search.best_params_
            best_score = random_search.best_score_
            
            # Predict on test set
            X_test = test_payload["X"]
            y_test = test_payload["y"]
            predictions = best_model.predict(X_test)
            
        except Exception as e:
            raise ValueError(f"Random Search failed: {e}")
        
        model_payload = {
            "estimator": best_model,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns", []),
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": f"RandomSearch_{model_type}",
            "best_params": best_params,
            "best_cv_score": float(best_score),
        }
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_cross_validation(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Perform K-Fold cross validation."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Cross Validation requires train/test data")
        
        model_type = instance.properties.get("model_type", "random_forest")
        k_folds = int(instance.properties.get("k_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy")
        random_state = int(instance.properties.get("random_state", "42"))
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        # Create model with default parameters
        model = self._create_base_model(model_type, problem_type, {})
        
        X_train = train_payload["X"]
        y_train = train_payload["y"]
        
        # Perform cross validation
        try:
            kfold = KFold(n_splits=k_folds, shuffle=True, random_state=random_state)
            cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring=scoring, n_jobs=-1)
            
            # Train final model on all training data
            model.fit(X_train, y_train)
            
            # Predict on test set
            X_test = test_payload["X"]
            y_test = test_payload["y"]
            predictions = model.predict(X_test)
            
        except Exception as e:
            raise ValueError(f"Cross Validation failed: {e}")
        
        model_payload = {
            "estimator": model,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns", []),
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": f"CV_{model_type}",
            "cv_scores": [float(score) for score in cv_scores],
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
        }
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_stratified_cv(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Perform Stratified K-Fold cross validation."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Stratified CV requires train/test data")
        
        model_type = instance.properties.get("model_type", "random_forest")
        k_folds = int(instance.properties.get("k_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy")
        random_state = int(instance.properties.get("random_state", "42"))
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        if problem_type != "classification":
            raise ValueError("Stratified CV is only for classification problems")
        
        # Create model with default parameters
        model = self._create_base_model(model_type, problem_type, {})
        
        X_train = train_payload["X"]
        y_train = train_payload["y"]
        
        # Perform stratified cross validation
        try:
            skfold = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=random_state)
            cv_scores = cross_val_score(model, X_train, y_train, cv=skfold, scoring=scoring, n_jobs=-1)
            
            # Train final model on all training data
            model.fit(X_train, y_train)
            
            # Predict on test set
            X_test = test_payload["X"]
            y_test = test_payload["y"]
            predictions = model.predict(X_test)
            
        except Exception as e:
            raise ValueError(f"Stratified CV failed: {e}")
        
        model_payload = {
            "estimator": model,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns", []),
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": f"StratifiedCV_{model_type}",
            "cv_scores": [float(score) for score in cv_scores],
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
        }
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_model_comparison(self, instance: NodeInstance, inputs: Dict[str, Any], graph: GraphModel) -> NodeExecutionResult:
        """Compare multiple trained models and select the best one based on comprehensive metrics."""
        # Collect all model inputs (similar to metrics node)
        model_inputs = inputs.get("models", [])
        
        # Fallback: if no models list, try single model input (backward compatibility)
        if not model_inputs:
            single_model = inputs.get("model")
            if single_model:
                model_inputs = [single_model]
        
        # If still no models, collect from connections
        if not model_inputs:
            for connection in graph.connections:
                if connection.target_node == instance.node_id and connection.source_port == "model":
                    source_key = (connection.source_node, "model")
                    if source_key in self._current_port_values:
                        model_inputs.append(self._current_port_values[source_key])
        
        if not model_inputs:
            raise ValueError("Model Comparison requires at least one model input")
        
        # Get optional test data (for re-evaluation if needed)
        test_payload = inputs.get("test_data")
        
        # Get primary metric for comparison (default based on problem type)
        primary_metric = instance.properties.get("primary_metric", "auto")
        
        comparison_results = []
        best_model_payload = None
        best_score = None
        best_model_name = None
        problem_type = None
        
        # Process each model
        for idx, model_payload in enumerate(model_inputs):
            if not isinstance(model_payload, dict):
                continue
            
            # Extract model information
            estimator = model_payload.get("estimator")
            y_true = model_payload.get("y_true")
            y_pred = model_payload.get("y_pred")
            X_test = model_payload.get("X_test")
            
            # If test data provided and model doesn't have predictions, make predictions
            if test_payload and (y_pred is None or y_true is None):
                if estimator is None:
                    continue
                if "X" in test_payload:
                    X_test = test_payload["X"]
                    y_pred = estimator.predict(X_test)
                if "y" in test_payload:
                    y_true = test_payload["y"]
            
            if y_true is None or y_pred is None:
                comparison_results.append({
                    "model_name": model_payload.get("algorithm", f"Model {idx + 1}"),
                    "node_id": model_payload.get("node_id", f"model_{idx}"),
                    "error": "Missing predictions or ground truth data",
                    "metrics": None,
                })
                continue
            
            # Determine problem type
            current_problem_type = model_payload.get("problem_type")
            if test_payload and not current_problem_type:
                current_problem_type = test_payload.get("problem_type")
            if not current_problem_type:
                # Infer from data
                unique_values = len(np.unique(y_true))
                current_problem_type = "classification" if unique_values <= 20 else "regression"
            
            if problem_type is None:
                problem_type = current_problem_type
            
            model_name = model_payload.get("algorithm", f"Model {idx + 1}")
            model_node_id = model_payload.get("node_id", f"model_{idx}")
            
            # Calculate comprehensive metrics
            metrics = {}
            primary_score = None
            
            try:
                if current_problem_type == "clustering":
                    # Clustering metrics
                    if X_test is not None:
                        try:
                            silhouette = float(silhouette_score(X_test, y_pred))
                            metrics["silhouette_score"] = silhouette
                            primary_score = silhouette
                        except Exception:  # noqa: BLE001
                            metrics["silhouette_score"] = None
                    else:
                        metrics["silhouette_score"] = None
                    
                    # Use silhouette as primary metric
                    if primary_metric == "auto":
                        primary_metric = "silhouette_score"
                
                elif current_problem_type == "regression":
                    # Regression metrics
                    metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
                    metrics["mse"] = float(mean_squared_error(y_true, y_pred))
                    metrics["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
                    metrics["r2"] = float(r2_score(y_true, y_pred))
                    
                    # Determine primary metric
                    if primary_metric == "auto":
                        primary_metric = "r2"
                    
                    if primary_metric == "r2":
                        primary_score = metrics["r2"]
                    elif primary_metric == "mae":
                        primary_score = -metrics["mae"]  # Negative for max comparison
                    elif primary_metric == "rmse":
                        primary_score = -metrics["rmse"]  # Negative for max comparison
                    elif primary_metric == "mse":
                        primary_score = -metrics["mse"]  # Negative for max comparison
                    else:
                        primary_score = metrics["r2"]  # Default to R2
                
                else:  # classification
                    # Classification metrics
                    cm = confusion_matrix(y_true, y_pred)
                    report_dict = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
                    
                    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
                    metrics["confusion_matrix"] = cm.tolist()
                    metrics["classification_report"] = report_dict
                    
                    # Extract per-class metrics if available
                    if isinstance(report_dict, dict):
                        # Get macro averages
                        if "macro avg" in report_dict:
                            metrics["precision_macro"] = float(report_dict["macro avg"].get("precision", 0))
                            metrics["recall_macro"] = float(report_dict["macro avg"].get("recall", 0))
                            metrics["f1_macro"] = float(report_dict["macro avg"].get("f1-score", 0))
                        
                        # Get weighted averages
                        if "weighted avg" in report_dict:
                            metrics["precision_weighted"] = float(report_dict["weighted avg"].get("precision", 0))
                            metrics["recall_weighted"] = float(report_dict["weighted avg"].get("recall", 0))
                            metrics["f1_weighted"] = float(report_dict["weighted avg"].get("f1-score", 0))
                    
                    # Determine primary metric
                    if primary_metric == "auto":
                        primary_metric = "accuracy"
                    
                    if primary_metric == "accuracy":
                        primary_score = metrics["accuracy"]
                    elif primary_metric == "f1_macro":
                        primary_score = metrics.get("f1_macro", metrics["accuracy"])
                    elif primary_metric == "f1_weighted":
                        primary_score = metrics.get("f1_weighted", metrics["accuracy"])
                    elif primary_metric == "precision_macro":
                        primary_score = metrics.get("precision_macro", metrics["accuracy"])
                    elif primary_metric == "recall_macro":
                        primary_score = metrics.get("recall_macro", metrics["accuracy"])
                    else:
                        primary_score = metrics["accuracy"]  # Default to accuracy
                
                # Store comparison result
                comparison_results.append({
                    "model_name": model_name,
                    "node_id": model_node_id,
                    "problem_type": current_problem_type,
                    "metrics": metrics,
                    "primary_metric": primary_metric,
                    "primary_score": primary_score,
                    "model_payload": model_payload,  # Keep reference to original model
                })
                
                # Track best model (higher primary_score is better)
                if primary_score is not None:
                    if best_score is None or primary_score > best_score:
                        best_score = primary_score
                        best_model_payload = model_payload
                        best_model_name = model_name
                
            except Exception as e:
                comparison_results.append({
                    "model_name": model_name,
                    "node_id": model_node_id,
                    "error": str(e),
                    "metrics": None,
                })
        
        if not comparison_results:
            raise ValueError("No models could be compared successfully")
        
        if best_model_payload is None:
            raise ValueError("No valid model found for comparison")
        
        # Prepare comparison summary
        comparison_summary = {
            "problem_type": problem_type,
            "primary_metric": primary_metric,
            "num_models": len(comparison_results),
            "best_model": best_model_name,
            "best_score": float(best_score) if best_score is not None else None,
            "results": comparison_results,
        }
        
        # Return comparison results and best model
        return NodeExecutionResult(
            outputs={
                "comparison_results": comparison_summary,
                "best_model": best_model_payload,  # Return the best model for further use
            }
        )

    def _exec_ensemble(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Create ensemble model using voting or stacking."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Ensemble requires train/test data")
        
        ensemble_type = instance.properties.get("ensemble_type", "voting")
        models_json = instance.properties.get("models", "[]")
        
        try:
            model_list = json.loads(models_json)
        except json.JSONDecodeError:
            raise ValueError("Ensemble: 'models' must be a valid JSON array")
        
        if not isinstance(model_list, list) or len(model_list) < 2:
            raise ValueError("Ensemble requires at least 2 models")
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        X_train = train_payload["X"]
        y_train = train_payload["y"]
        X_test = test_payload["X"]
        y_test = test_payload["y"]
        
        # Create base estimators
        estimators = []
        for i, model_name in enumerate(model_list):
            model = self._create_base_model(model_name, problem_type, {})
            estimators.append((f"{model_name}_{i}", model))
        
        # Create ensemble
        try:
            if ensemble_type == "voting":
                if problem_type == "classification":
                    ensemble = VotingClassifier(estimators=estimators, voting='soft')
                else:
                    ensemble = VotingRegressor(estimators=estimators)
            elif ensemble_type == "stacking":
                if problem_type == "classification":
                    ensemble = StackingClassifier(estimators=estimators, cv=5)
                else:
                    ensemble = StackingRegressor(estimators=estimators, cv=5)
            else:
                raise ValueError(f"Unknown ensemble type: {ensemble_type}")
            
            ensemble.fit(X_train, y_train)
            predictions = ensemble.predict(X_test)
            
        except Exception as e:
            raise ValueError(f"Ensemble creation failed: {e}")
        
        model_payload = {
            "estimator": ensemble,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_payload.get("dataset_id") or test_payload.get("dataset_id"),
            "dataset_name": train_payload.get("dataset_name") or test_payload.get("dataset_name"),
            "raw_schema": train_payload.get("raw_schema"),
            "encoded_columns": train_payload.get("encoded_columns", []),
            "preprocessors": train_payload.get("preprocessors", []),
            "algorithm": f"{ensemble_type.title()}Ensemble",
            "base_models": model_list,
        }
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_feature_selection(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Select or extract features using various methods.
        
        Selection Mode: SelectKBest, RFE (filter/wrapper methods)
        Extraction Mode: PCA, Kernel PCA, Factor Analysis, ICA, Truncated SVD (dimensionality reduction)
        
        Data leakage prevention:
        - Target column is never used as a feature: stripped from X when present; logged if auto-removed.
        - Fitters use only train data: fit/fit_transform on X_train (and y_train for selection); test is only transformed.
        """
        extraction_mode = instance.properties.get("extraction_mode", "false") == "true"
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Feature Selection/Extraction requires train and test inputs. Connect nodes that provide 'train' and 'test' (e.g. Train/Test Split or pre-defined train/test datasets).")
        
        def _normalize_payload(name: str, payload: dict, is_extraction: bool) -> tuple:
            """Normalize payload to (X, y). Accepts X/y (Train/Test Split) or data/target (pre-defined sets).
            In extraction mode, target is ignored: only features (X or data) are used.
            """
            if not isinstance(payload, dict):
                raise ValueError(f"Feature Selection: '{name}' input must be a dict. Got {type(payload).__name__}.")
            keys = list(payload.keys())
            # Format 1: X and optional y (from Train/Test Split)
            if "X" in payload:
                X = payload["X"]
                y = None if is_extraction else payload.get("y")
                return X, y
            # Format 2: data (and optionally target for selection mode)
            if "data" in payload:
                data = payload["data"]
                if not isinstance(data, pd.DataFrame):
                    data = pd.DataFrame(data) if data is not None else None
                if data is None or data.empty:
                    raise ValueError(f"Feature Selection: '{name}' payload 'data' is empty or invalid.")
                # Extraction: use features only; strip target if present to avoid leakage
                if is_extraction:
                    target_col = payload.get("target")
                    if isinstance(target_col, str) and target_col.strip() and target_col in data.columns:
                        data = data.drop(columns=[target_col])
                    return data, None
                # Selection: need target to compute scores / RFE
                target = payload.get("target")
                if target is None or (isinstance(target, str) and not target.strip()):
                    return data, None
                if isinstance(target, str):
                    if target not in data.columns:
                        raise ValueError(f"Feature Selection (selection mode): '{name}' target column '{target}' not found in data.")
                    y = data[target]
                    X = data.drop(columns=[target])
                else:
                    y = target
                    target_name = getattr(y, "name", None)
                    if target_name and target_name in data.columns:
                        X = data.drop(columns=[target_name])
                    else:
                        X = data
                return X, y
            raise ValueError(
                f"Feature Selection: '{name}' payload must contain 'X' (features) or 'data' (dataframe). Got keys: {keys}."
            )
        
        X_train, y_train = _normalize_payload("train", train_payload, extraction_mode)
        X_test, y_test = _normalize_payload("test", test_payload, extraction_mode)
        
        # Only selection mode needs target (SelectKBest/RFE use y)
        if not extraction_mode:
            if y_train is None or y_test is None:
                raise ValueError(
                    "Feature Selection (selection mode) requires a target. "
                    "Assign Target Column on this node and ensure train/test include the target (e.g. 'y' or 'target')."
                )
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        # Ensure X_train and X_test are DataFrames
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        
        # Data leakage guard: target must never be in X (fit/transform must use features only)
        logger = logging.getLogger(__name__)
        target_candidates = set()
        if y_train is not None and getattr(y_train, "name", None):
            target_candidates.add(y_train.name)
        if y_test is not None and getattr(y_test, "name", None):
            target_candidates.add(y_test.name)
        for p in (train_payload, test_payload):
            t = p.get("target") if isinstance(p, dict) else None
            if isinstance(t, str) and t.strip():
                target_candidates.add(t.strip())
        tc = instance.properties.get("target_column") or ""
        if isinstance(tc, str) and tc.strip():
            target_candidates.add(tc.strip())
        for target_name in target_candidates:
            if not target_name:
                continue
            dropped = []
            if target_name in X_train.columns:
                X_train = X_train.drop(columns=[target_name])
                dropped.append("train")
            if target_name in X_test.columns:
                X_test = X_test.drop(columns=[target_name])
                dropped.append("test")
            if dropped:
                logger.warning(
                    "Feature Selection/Extraction: removed target column '%s' from X (%s) to prevent data leakage. "
                    "Target must not be used as a feature.",
                    target_name, ", ".join(dropped)
                )
        
        n_features = X_train.shape[1]
        if n_features < 1:
            raise ValueError(
                "Feature Selection/Extraction: no feature columns left after removing target. "
                "Ensure input has at least one non-target column."
            )
        
        if extraction_mode:
            # Feature Extraction Methods (dimensionality reduction)
            from sklearn.decomposition import PCA, KernelPCA, FactorAnalysis, FastICA, TruncatedSVD
            
            extraction_method = instance.properties.get("extraction_method", "pca")
            n_components = int(instance.properties.get("n_components", "5"))
            
            # Cap n_components at n-1 to ensure dimensionality reduction
            max_components = n_features - 1
            if max_components < 1:
                max_components = 1
            n_components = min(n_components, max_components)
            
            try:
                if extraction_method == "pca":
                    extractor = PCA(n_components=n_components, random_state=42)
                    X_train_transformed = extractor.fit_transform(X_train)
                    X_test_transformed = extractor.transform(X_test)
                    
                elif extraction_method == "kernel_pca":
                    kernel = instance.properties.get("kernel", "rbf")
                    extractor = KernelPCA(n_components=n_components, kernel=kernel, random_state=42)
                    X_train_transformed = extractor.fit_transform(X_train)
                    X_test_transformed = extractor.transform(X_test)
                    
                elif extraction_method == "factor_analysis":
                    extractor = FactorAnalysis(n_components=n_components, random_state=42)
                    X_train_transformed = extractor.fit_transform(X_train)
                    X_test_transformed = extractor.transform(X_test)
                    
                elif extraction_method == "ica":
                    extractor = FastICA(n_components=n_components, random_state=42, max_iter=500)
                    X_train_transformed = extractor.fit_transform(X_train)
                    X_test_transformed = extractor.transform(X_test)
                    
                elif extraction_method == "truncated_svd":
                    extractor = TruncatedSVD(n_components=n_components, random_state=42)
                    X_train_transformed = extractor.fit_transform(X_train)
                    X_test_transformed = extractor.transform(X_test)
                    
                else:
                    raise ValueError(f"Unknown extraction method: {extraction_method}")
                
                # Create feature names for extracted components
                feature_names = [f"component_{i+1}" for i in range(n_components)]
                
                # Convert to DataFrame
                X_train_result = pd.DataFrame(X_train_transformed, columns=feature_names, index=X_train.index)
                X_test_result = pd.DataFrame(X_test_transformed, columns=feature_names, index=X_test.index)
                
            except Exception as e:
                raise ValueError(f"Feature Extraction failed: {e}")
            
        else:
            # Feature Selection Methods (original logic)
            method = instance.properties.get("method", "select_k_best")
            k = int(instance.properties.get("k", "10"))
            
            try:
                if method == "select_k_best":
                    score_func = f_classif if problem_type == "classification" else f_regression
                    selector = SelectKBest(score_func=score_func, k=min(k, X_train.shape[1]))
                    X_train_selected = selector.fit_transform(X_train, y_train)
                    X_test_selected = selector.transform(X_test)
                    feature_names = X_train.columns[selector.get_support()].tolist()
                    
                elif method == "rfe":
                    # Use a simple base estimator for RFE
                    base_estimator = LogisticRegression(max_iter=1000, random_state=42) if problem_type == "classification" else LinearRegression()
                    selector = RFE(estimator=base_estimator, n_features_to_select=min(k, X_train.shape[1]))
                    X_train_selected = selector.fit_transform(X_train, y_train)
                    X_test_selected = selector.transform(X_test)
                    feature_names = X_train.columns[selector.get_support()].tolist()
                    
                else:
                    raise ValueError(f"Unknown feature selection method: {method}")
                
                # Convert back to DataFrame with selected columns
                if isinstance(X_train_selected, np.ndarray):
                    X_train_result = pd.DataFrame(X_train_selected, columns=feature_names, index=X_train.index)
                else:
                    X_train_result = X_train_selected
                if isinstance(X_test_selected, np.ndarray):
                    X_test_result = pd.DataFrame(X_test_selected, columns=feature_names, index=X_test.index)
                else:
                    X_test_result = X_test_selected
                
            except Exception as e:
                raise ValueError(f"Feature Selection failed: {e}")
        
        return NodeExecutionResult(
            outputs={
                "train": {
                    "X": X_train_result,
                    "y": y_train,
                    "problem_type": problem_type,
                    "dataset_id": train_payload.get("dataset_id"),
                    "dataset_name": train_payload.get("dataset_name"),
                    "raw_schema": train_payload.get("raw_schema"),
                    "encoded_columns": feature_names,
                    "preprocessors": train_payload.get("preprocessors", []),
                },
                "test": {
                    "X": X_test_result,
                    "y": y_test,
                    "problem_type": problem_type,
                    "dataset_id": test_payload.get("dataset_id"),
                    "dataset_name": test_payload.get("dataset_name"),
                    "raw_schema": test_payload.get("raw_schema"),
                    "encoded_columns": feature_names,
                    "preprocessors": test_payload.get("preprocessors", []),
                }
            }
        )

    # Phase 5: Production Features - Error Handling
    
    def _exec_try_catch(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Try/Catch node - catches exceptions and routes to error output."""
        input_data = inputs.get("input")
        try:
            # Try to pass through the input (in a real scenario, this would execute protected nodes)
            # For now, we just pass through successfully
            return NodeExecutionResult(
                outputs={
                    "success": input_data,
                    "error": None,
                    "error_message": None,
                }
            )
        except Exception as e:
            return NodeExecutionResult(
                outputs={
                    "success": None,
                    "error": str(e),
                    "error_message": str(e),
                }
            )
    
    def _exec_retry(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Retry node - retries failed operations."""
        input_data = inputs.get("input")
        max_retries = int(instance.properties.get("max_retries", "3"))
        retry_delay = float(instance.properties.get("retry_delay", "0.0"))
        
        last_error = None
        for attempt in range(max_retries):
            try:
                # In a real scenario, this would re-execute the connected node
                # For now, we just pass through the input
                if retry_delay > 0 and attempt > 0:
                    import time
                    time.sleep(retry_delay)
                return NodeExecutionResult(
                    outputs={
                        "output": input_data,
                        "error": None,
                    }
                )
            except Exception as e:
                last_error = e
                if attempt == max_retries - 1:
                    return NodeExecutionResult(
                        outputs={
                            "output": None,
                            "error": str(e),
                        }
                    )
        
        return NodeExecutionResult(
            outputs={
                "output": None,
                "error": str(last_error) if last_error else "Max retries exceeded",
            }
        )
    
    def _exec_validate(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Validate node - validates data against rules."""
        data = inputs.get("data")
        validation_rules = instance.properties.get("validation_rules", "")
        
        if not validation_rules:
            # No rules specified, pass through
            return NodeExecutionResult(
                outputs={
                    "valid_data": data,
                    "error": None,
                }
            )
        
        try:
            # Basic validation - check if data is not None/empty
            if data is None:
                raise ValueError("Data is None")
            
            # Check if DataFrame
            if isinstance(data, dict) and "data" in data:
                df = data["data"]
                if df is None or (hasattr(df, "empty") and df.empty):
                    raise ValueError("DataFrame is empty")
            
            # Additional validation can be added based on rules
            # For now, basic checks pass
            return NodeExecutionResult(
                outputs={
                    "valid_data": data,
                    "error": None,
                }
            )
        except Exception as e:
            return NodeExecutionResult(
                outputs={
                    "valid_data": None,
                    "error": str(e),
                }
            )
    
    # Phase 5: Production Features - Debugging & Monitoring
    
    def _exec_log(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Log node - logs messages and data to console panel."""
        data = inputs.get("data")
        message = instance.properties.get("message", "")
        log_level = instance.properties.get("log_level", "INFO")
        log_to_file = instance.properties.get("log_to_file", "false").lower() == "true"
        log_file_path = instance.properties.get("log_file_path", "pipeline.log")
        
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        # Build console output
        lines = []
        log_prefix = f"[{timestamp}] [{log_level}]"
        
        if message:
            lines.append(f"{log_prefix} {message}")
        else:
            lines.append(f"{log_prefix} Data logged")
        
        # Add data information
        if data is not None:
            lines.append("")
            # Handle DataFrame payload
            if isinstance(data, dict) and "data" in data:
                df = data.get("data")
                if isinstance(df, pd.DataFrame):
                    lines.append(f">>> DataFrame shape: {df.shape}")
                    lines.append(f">>> Memory: {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
                    lines.append(f">>> Columns: {len(df.columns)}")
                    if df.columns.tolist():
                        cols_preview = ", ".join(df.columns.tolist()[:10])
                        if len(df.columns) > 10:
                            cols_preview += f" ... ({len(df.columns) - 10} more)"
                        lines.append(f">>> Column names: {cols_preview}")
                else:
                    lines.append(f">>> Data type: {type(df).__name__}")
            elif isinstance(data, pd.DataFrame):
                lines.append(f">>> DataFrame shape: {data.shape}")
                lines.append(f">>> Memory: {data.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
                lines.append(f">>> Columns: {len(data.columns)}")
            else:
                data_type = type(data).__name__
                data_str = str(data)
                if len(data_str) > 100:
                    data_str = data_str[:97] + "..."
                lines.append(f">>> Data type: {data_type}")
                lines.append(f">>> Value: {data_str}")
        else:
            lines.append(">>> No data provided")
        
        console_output = "\n".join(lines)
        
        # Also print to standard output for backward compatibility
        print(console_output)
        
        # Log to file if requested
        if log_to_file:
            try:
                with open(log_file_path, "a", encoding="utf-8") as f:
                    f.write(console_output + "\n")
            except Exception as e:
                print(f"Warning: Failed to write to log file: {e}")
        
        # Pass through data and output to console panel
        return NodeExecutionResult(outputs={
            "data": data,
            "console_output": console_output
        })
    
    def _exec_inspect(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Inspect node - provides quick data summary in console panel."""
        data = inputs.get("data")
        show_summary = instance.properties.get("show_summary", "true").lower() == "true"
        
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        lines = []
        lines.append(f"[{timestamp}] Inspect: Data Summary")
        lines.append("=" * 60)
        
        if data is None:
            lines.append(">>> No data provided")
            console_output = "\n".join(lines)
            return NodeExecutionResult(outputs={
                "data": data,
                "console_output": console_output
            })
        
        # Handle DataFrame payload (from dataset nodes)
        if isinstance(data, dict) and "data" in data:
            df = data.get("data")
            dataset_name = data.get("dataset_name", "DataFrame")
            
            if isinstance(df, pd.DataFrame):
                lines.append(f">>> Dataset: {dataset_name}")
                lines.append(f">>> Shape: ({df.shape[0]} rows, {df.shape[1]} columns)")
                
                # Memory usage
                memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
                lines.append(f">>> Memory: {memory_mb:.2f} MB")
                
                # Column information
                lines.append("")
                lines.append(">>> Column Types:")
                dtype_counts = df.dtypes.value_counts()
                for dtype, count in dtype_counts.items():
                    lines.append(f"    {dtype}: {count}")
                
                # Missing values
                missing = df.isnull().sum()
                total_missing = missing.sum()
                if total_missing > 0:
                    lines.append("")
                    lines.append(f">>> Missing Values: {total_missing} total")
                    cols_with_missing = missing[missing > 0].head(5)
                    for col, count in cols_with_missing.items():
                        pct = (count / len(df)) * 100
                        lines.append(f"    {col}: {count} ({pct:.1f}%)")
                else:
                    lines.append("")
                    lines.append(">>> Missing Values: None")
                
                # Column names preview
                lines.append("")
                lines.append(f">>> Columns ({len(df.columns)}):")
                cols_list = df.columns.tolist()
                for i in range(0, min(10, len(cols_list)), 2):
                    if i + 1 < len(cols_list):
                        lines.append(f"    {cols_list[i]}, {cols_list[i+1]}")
                    else:
                        lines.append(f"    {cols_list[i]}")
                if len(cols_list) > 10:
                    lines.append(f"    ... and {len(cols_list) - 10} more")
                
                # Sample data
                if show_summary:
                    lines.append("")
                    lines.append(">>> Sample Data (first 3 rows):")
                    sample_str = df.head(3).to_string(max_cols=6)
                    for line in sample_str.split("\n"):
                        lines.append(f"    {line}")
                
                # Target column if available
                target = data.get("target")
                if target:
                    lines.append("")
                    lines.append(f">>> Target Column: {target}")
            else:
                lines.append(f">>> Data type: {type(df).__name__}")
                lines.append(f">>> Value: {str(df)[:100]}")
        
        # Handle direct DataFrame
        elif isinstance(data, pd.DataFrame):
            df = data
            lines.append(f">>> Shape: ({df.shape[0]} rows, {df.shape[1]} columns)")
            
            memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
            lines.append(f">>> Memory: {memory_mb:.2f} MB")
            
            lines.append("")
            lines.append(">>> Column Types:")
            dtype_counts = df.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                lines.append(f"    {dtype}: {count}")
            
            missing = df.isnull().sum().sum()
            lines.append("")
            lines.append(f">>> Missing Values: {missing} total")
            
            if show_summary:
                lines.append("")
                lines.append(">>> Sample Data (first 3 rows):")
                sample_str = df.head(3).to_string(max_cols=6)
                for line in sample_str.split("\n"):
                    lines.append(f"    {line}")
        
        # Handle other data types
        else:
            data_type = type(data).__name__
            lines.append(f">>> Data type: {data_type}")
            
            if isinstance(data, (list, tuple)):
                lines.append(f">>> Length: {len(data)}")
                if len(data) > 0:
                    lines.append(f">>> First item type: {type(data[0]).__name__}")
            elif isinstance(data, dict):
                lines.append(f">>> Keys: {len(data)}")
                keys_preview = list(data.keys())[:10]
                lines.append(f">>> Key names: {', '.join(str(k) for k in keys_preview)}")
                if len(data) > 10:
                    lines.append(f"    ... and {len(data) - 10} more")
            else:
                data_str = str(data)
                if len(data_str) > 200:
                    data_str = data_str[:197] + "..."
                lines.append(f">>> Value: {data_str}")
        
        lines.append("=" * 60)
        console_output = "\n".join(lines)
        
        # Pass through data and output to console panel
        return NodeExecutionResult(outputs={
            "data": data,
            "console_output": console_output
        })
    
    def _exec_statistics(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Statistics node - calculates comprehensive statistical measures for selected columns."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Statistics node requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        
        # Get selected columns from properties (changed from selected_columns to columns)
        columns_str = instance.properties.get("columns", "")
        if not columns_str:
            # If no columns selected, use all numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            selected_columns = numeric_cols
        else:
            # Parse comma-separated column names
            selected_columns = [col.strip() for col in columns_str.split(",") if col.strip()]
        
        # Get selected statistics methods (comma-separated list of individual method names)
        methods_str = instance.properties.get("statistics_methods", "")
        if not methods_str:
            # If no methods selected, use all methods
            selected_methods = [
                "mean", "median", "mode",  # Central Tendency
                "std_dev", "variance", "min", "max", "range",  # Dispersion
                "q1", "q2", "q3", "iqr",  # Quartiles
                "skewness", "kurtosis",  # Shape
                "count", "null_count", "null_percentage",  # Missing
            ]
        else:
            # Parse comma-separated method names
            selected_methods = [m.strip() for m in methods_str.split(",") if m.strip()]
        
        # Filter to only numeric columns that exist in dataframe
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_columns = [col for col in selected_columns if col in numeric_cols and col in df.columns]
        
        if not selected_columns:
            # No valid numeric columns selected
            import datetime
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            console_output = f"[{timestamp}] Statistics\n>>> No numeric columns selected or available"
            return NodeExecutionResult(outputs={
                "statistics": {},
                "console_output": console_output
            })
        
        # Calculate statistics for each column
        stats_dict = {}
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        lines = []
        lines.append(f"[{timestamp}] Statistics")
        lines.append("=" * 60)
        lines.append(f">>> Dataset: {payload.get('dataset_name', 'DataFrame')}")
        lines.append(f">>> Shape: ({df.shape[0]} rows, {df.shape[1]} columns)")
        lines.append(f">>> Selected Columns: {len(selected_columns)}")
        lines.append(f">>> Selected Methods: {len(selected_methods)}")
        lines.append("")
        
        for col in selected_columns:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            
            col_stats = {}
            
            # Central Tendency
            if "mean" in selected_methods:
                col_stats["mean"] = float(col_data.mean())
            if "median" in selected_methods:
                col_stats["median"] = float(col_data.median())
            if "mode" in selected_methods:
                mode_result = col_data.mode()
                col_stats["mode"] = float(mode_result.iloc[0]) if len(mode_result) > 0 else None
            
            # Dispersion
            if "std_dev" in selected_methods:
                col_stats["std_dev"] = float(col_data.std())
            if "variance" in selected_methods:
                col_stats["variance"] = float(col_data.var())
            if "min" in selected_methods:
                col_stats["min"] = float(col_data.min())
            if "max" in selected_methods:
                col_stats["max"] = float(col_data.max())
            if "range" in selected_methods:
                col_stats["range"] = float(col_data.max() - col_data.min())
            
            # Quartiles and IQR
            if "q1" in selected_methods:
                col_stats["q1"] = float(col_data.quantile(0.25))
            if "q2" in selected_methods:
                col_stats["q2"] = float(col_data.quantile(0.50))
            if "q3" in selected_methods:
                col_stats["q3"] = float(col_data.quantile(0.75))
            if "iqr" in selected_methods:
                col_stats["iqr"] = float(col_data.quantile(0.75) - col_data.quantile(0.25))
            
            # Shape (skewness and kurtosis)
            if "skewness" in selected_methods:
                try:
                    if SCIPY_AVAILABLE:
                        from scipy import stats as scipy_stats
                        col_stats["skewness"] = float(scipy_stats.skew(col_data))
                    else:
                        col_stats["skewness"] = float(col_data.skew()) if hasattr(col_data, 'skew') else None
                except Exception:
                    col_stats["skewness"] = None
            
            if "kurtosis" in selected_methods:
                try:
                    if SCIPY_AVAILABLE:
                        from scipy import stats as scipy_stats
                        col_stats["kurtosis"] = float(scipy_stats.kurtosis(col_data))
                    else:
                        col_stats["kurtosis"] = float(col_data.kurtosis()) if hasattr(col_data, 'kurtosis') else None
                except Exception:
                    col_stats["kurtosis"] = None
            
            # Missing value stats
            if "count" in selected_methods:
                col_stats["count"] = int(len(col_data))
            if "null_count" in selected_methods:
                col_stats["null_count"] = int(df[col].isnull().sum())
            if "null_percentage" in selected_methods:
                null_count = int(df[col].isnull().sum())
                col_stats["null_percentage"] = float((null_count / len(df)) * 100)
            
            stats_dict[col] = col_stats
            
            # Format console output for this column
            lines.append(f">>> Column: {col}")
            
            # Missing info first
            if "count" in col_stats or "null_count" in col_stats:
                count_str = str(col_stats.get('count', 'N/A'))
                null_str = str(col_stats.get('null_count', 'N/A'))
                null_pct = col_stats.get('null_percentage', 0)
                lines.append(f"    Count: {count_str} | Null: {null_str} ({null_pct:.1f}%)")
                lines.append("")
            
            # Central Tendency
            central_stats = [k for k in ["mean", "median", "mode"] if k in col_stats]
            if central_stats:
                lines.append("    Central Tendency:")
                if "mean" in col_stats:
                    lines.append(f"      Mean:   {col_stats['mean']:.4f}")
                if "median" in col_stats:
                    lines.append(f"      Median: {col_stats['median']:.4f}")
                if "mode" in col_stats and col_stats['mode'] is not None:
                    lines.append(f"      Mode:   {col_stats['mode']:.4f}")
                lines.append("")
            
            # Dispersion
            disp_stats = [k for k in ["std_dev", "variance", "min", "max", "range"] if k in col_stats]
            if disp_stats:
                lines.append("    Dispersion:")
                if "std_dev" in col_stats:
                    lines.append(f"      Std Dev:  {col_stats['std_dev']:.4f}")
                if "variance" in col_stats:
                    lines.append(f"      Variance: {col_stats['variance']:.4f}")
                if "min" in col_stats and "max" in col_stats:
                    if "range" in col_stats:
                        lines.append(f"      Range:    {col_stats['range']:.4f} [{col_stats['min']:.4f} to {col_stats['max']:.4f}]")
                    else:
                        lines.append(f"      Min:      {col_stats['min']:.4f}")
                        lines.append(f"      Max:      {col_stats['max']:.4f}")
                elif "min" in col_stats:
                    lines.append(f"      Min:      {col_stats['min']:.4f}")
                elif "max" in col_stats:
                    lines.append(f"      Max:      {col_stats['max']:.4f}")
                lines.append("")
            
            # Quartiles
            quart_stats = [k for k in ["q1", "q2", "q3", "iqr"] if k in col_stats]
            if quart_stats:
                lines.append("    Quartiles:")
                if "iqr" in col_stats and "q1" in col_stats and "q2" in col_stats and "q3" in col_stats:
                    lines.append(f"      IQR:      {col_stats['iqr']:.4f} [Q1: {col_stats['q1']:.4f}, Q2: {col_stats['q2']:.4f}, Q3: {col_stats['q3']:.4f}]")
                else:
                    if "q1" in col_stats:
                        lines.append(f"      Q1:       {col_stats['q1']:.4f}")
                    if "q2" in col_stats:
                        lines.append(f"      Q2:       {col_stats['q2']:.4f}")
                    if "q3" in col_stats:
                        lines.append(f"      Q3:       {col_stats['q3']:.4f}")
                    if "iqr" in col_stats:
                        lines.append(f"      IQR:      {col_stats['iqr']:.4f}")
                lines.append("")
            
            # Shape
            shape_stats = [k for k in ["skewness", "kurtosis"] if k in col_stats and col_stats[k] is not None]
            if shape_stats:
                lines.append("    Shape:")
                if "skewness" in col_stats and col_stats["skewness"] is not None:
                    lines.append(f"      Skewness: {col_stats['skewness']:.4f}")
                if "kurtosis" in col_stats and col_stats["kurtosis"] is not None:
                    lines.append(f"      Kurtosis: {col_stats['kurtosis']:.4f}")
                lines.append("")
            
            lines.append("-" * 60)
            lines.append("")
        
        console_output = "\n".join(lines)
        
        return NodeExecutionResult(outputs={
            "dataframe": payload,
            "statistics": stats_dict,
            "console_output": console_output
        })
    
    def _exec_breakpoint(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Breakpoint node - pauses pipeline execution if active.
        
        Works like VS Code debugger breakpoints:
        - Active breakpoint stops execution immediately, allowing inspection
        - User can resume to continue from where they left off
        - Data passes through unchanged when resumed
        
        Supports multiple inputs/outputs for Jupyter-like cell execution.
        """
        import pandas as pd
        
        # Check if breakpoint is active
        is_active = instance.properties.get("active", "true").lower() == "true"
        
        # Get number of ports
        try:
            num_ports = int(instance.properties.get("num_ports", "1"))
            num_ports = max(1, min(10, num_ports))
        except (ValueError, TypeError):
            num_ports = 1
        
        # Collect all inputs and build outputs - pass through everything
        outputs = {}
        
        # Handle numbered ports (input_1 -> output_1, etc.)
        for i in range(num_ports):
            input_key = f"input_{i+1}"
            output_key = f"output_{i+1}"
            value = inputs.get(input_key)
            if value is not None:
                outputs[output_key] = value
                # For the first port, also output on 'dataframe' for compatibility
                if i == 0 and isinstance(value, pd.DataFrame):
                    outputs["dataframe"] = value
        
        # Also pass through any non-numbered inputs for backward compatibility
        for key, value in inputs.items():
            if value is not None:
                if key == "input":
                    outputs["output"] = value
                    if "output_1" not in outputs:
                        outputs["output_1"] = value
                    if isinstance(value, pd.DataFrame) and "dataframe" not in outputs:
                        outputs["dataframe"] = value
                elif key == "dataframe":
                    outputs["dataframe"] = value
                    if "output_1" not in outputs:
                        outputs["output_1"] = value
                elif not key.startswith("input_"):
                    outputs[key] = value
        
        # If not active, just pass through without pausing
        if not is_active:
            return NodeExecutionResult(outputs=outputs)
        
        # ACTIVE BREAKPOINT - Set pause state IMMEDIATELY
        # This triggers the pipeline to stop after this node
        self._paused = True
        self._pause_node_id = instance.node_id
        
        return NodeExecutionResult(outputs=outputs)
    
    def _exec_extract(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Extract node - comprehensive metadata extraction for models and datasets.
        
        Detects input type and extracts relevant metadata:
        - Models: type, problem type, features, importances, hyperparameters, metrics
        - Datasets: shape, columns, dtypes, missing values, target info
        
        Outputs metadata dict and passes through original data unchanged.
        """
        import datetime
        
        data = inputs.get("input")
        detail_level = instance.properties.get("detail_level", "standard")
        include_sample = instance.properties.get("include_sample_data", "false").lower() == "true"
        
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        # Detect data type and extract metadata
        # Order matters: check specific types before generic ones
        if data is None:
            metadata = {"detected_type": "none", "error": "No input connected"}
            lines = [
                f"[{timestamp}] Extract: No Data",
                "=" * 60,
                ">>> No input data provided",
            ]
        # Phase 2: Check for CV results (has cv_scores)
        elif self._is_cv_payload(data):
            metadata, lines = self._extract_cv_metadata(data, detail_level, timestamp)
        # Phase 2: Check for hyperparameter tuning results (has best_params + cv_results or grid/random search markers)
        elif self._is_hyperparameter_tuning_payload(data):
            metadata, lines = self._extract_hyperparameter_tuning_metadata(data, detail_level, timestamp)
        # Phase 2: Check for feature selection results (has selected_features or feature_scores)
        elif self._is_feature_selection_payload(data):
            metadata, lines = self._extract_feature_selection_metadata(data, detail_level, timestamp)
        # Phase 2: Check for SHAP results (has shap_values)
        elif self._is_shap_payload(data):
            metadata, lines = self._extract_shap_metadata(data, detail_level, timestamp)
        # Phase 2: Check for ensemble model (has base_models or ensemble_type marker)
        elif self._is_ensemble_payload(data):
            metadata, lines = self._extract_ensemble_metadata(data, detail_level, timestamp)
        # Phase 2: Check for statistics output (has statistics dict)
        elif self._is_statistics_payload(data):
            metadata, lines = self._extract_statistics_metadata(data, detail_level, timestamp)
        # Phase 2: Check for data profiler findings (has findings list)
        elif self._is_profiler_payload(data):
            metadata, lines = self._extract_profiler_metadata(data, detail_level, timestamp)
        # Phase 1: Model payload (has estimator)
        elif self._is_model_payload(data):
            metadata, lines = self._extract_model_metadata(data, detail_level, include_sample, timestamp)
        # Phase 1: Dataset payload (has data with DataFrame)
        elif self._is_dataset_payload(data):
            metadata, lines = self._extract_dataset_metadata(data, detail_level, include_sample, timestamp)
        else:
            # Unknown type - try basic extraction
            metadata, lines = self._extract_unknown_metadata(data, detail_level, timestamp)
        
        lines.append("=" * 60)
        console_output = "\n".join(lines)
        
        # Include console_output in metadata so connecting metadata to Console shows all details
        metadata["_console_output"] = console_output
        
        return NodeExecutionResult(outputs={
            "metadata": metadata,
            "passthrough": data,
            "console_output": console_output,
        })
    
    def _is_model_payload(self, data: Any) -> bool:
        """Check if data is a model payload (has 'estimator' key)."""
        if isinstance(data, dict):
            return "estimator" in data or "model" in data
        return False
    
    def _is_dataset_payload(self, data: Any) -> bool:
        """Check if data is a dataset payload (has 'data' key with DataFrame)."""
        if isinstance(data, dict) and "data" in data:
            return isinstance(data["data"], pd.DataFrame)
        return isinstance(data, pd.DataFrame)
    
    def _extract_model_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        include_sample: bool,
        timestamp: str
    ) -> tuple:
        """Extract metadata from a trained model payload."""
        metadata = {
            "detected_type": "model",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Trained Model",
            "=" * 60,
        ]
        
        # Get estimator
        estimator = data.get("estimator") or data.get("model")
        if estimator is None:
            metadata["error"] = "No estimator found in model payload"
            lines.append(">>> Error: No estimator found")
            return metadata, lines
        
        # Model type
        model_type = type(estimator).__name__
        metadata["model_type"] = model_type
        lines.append(f">>> Type: {model_type}")
        
        # Algorithm (from payload or estimator)
        algorithm = data.get("algorithm", model_type)
        metadata["algorithm"] = algorithm
        if algorithm != model_type:
            lines.append(f">>> Algorithm: {algorithm}")
        
        # Problem type
        problem_type = data.get("problem_type", "unknown")
        if problem_type == "unknown":
            # Try to detect from estimator
            problem_type = self._detect_problem_type(estimator)
        metadata["problem_type"] = problem_type
        lines.append(f">>> Problem Type: {problem_type}")
        
        # Target column (from saved model or dataset info)
        target_column = data.get("target_column") or data.get("target")
        if target_column:
            metadata["target_column"] = target_column
            lines.append(f">>> Target Column: {target_column}")
        
        # Feature information
        feature_names = data.get("feature_names") or data.get("feature_columns", [])
        if not feature_names and hasattr(estimator, "feature_names_in_"):
            feature_names = list(estimator.feature_names_in_)
        
        # Also try encoded_columns if feature_names is empty
        if not feature_names:
            feature_names = data.get("encoded_columns", [])
        
        n_features = data.get("n_features")
        if n_features is None:
            n_features = len(feature_names) if feature_names else None
        if n_features is None and hasattr(estimator, "n_features_in_"):
            n_features = estimator.n_features_in_
        
        if n_features:
            metadata["n_features"] = n_features
            lines.append(f">>> Features: {n_features}")
        
        if feature_names and detail_level in ("standard", "verbose"):
            metadata["feature_names"] = list(feature_names)
            if len(feature_names) <= 10 or detail_level == "verbose":
                lines.append(f">>> Feature Names:")
                for i, name in enumerate(feature_names[:20]):
                    lines.append(f"    {name}")
                if len(feature_names) > 20:
                    lines.append(f"    ... and {len(feature_names) - 20} more")
            else:
                lines.append(f">>> Feature Names: {', '.join(feature_names[:5])}...")
        
        # Feature schema details (from saved model)
        feature_schema = data.get("feature_schema", [])
        if feature_schema and detail_level == "verbose":
            lines.append(">>> Feature Schema:")
            for spec in feature_schema[:15]:
                if isinstance(spec, dict):
                    name = spec.get("name", "?")
                    kind = spec.get("kind", "?")
                    dtype = spec.get("dtype", "?")
                    lines.append(f"    {name}: {kind} ({dtype})")
            if len(feature_schema) > 15:
                lines.append(f"    ... and {len(feature_schema) - 15} more")
        
        # Feature importances - check pre-extracted first, then extract from estimator
        feature_importances = data.get("feature_importances", {})
        if not feature_importances and hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            if feature_names and len(feature_names) == len(importances):
                feature_importances = dict(zip(feature_names, importances))
            else:
                enc_cols = data.get("encoded_columns", [])
                if enc_cols and len(enc_cols) == len(importances):
                    feature_importances = dict(zip(enc_cols, importances))
                else:
                    feature_importances = {f"feature_{i}": float(imp) for i, imp in enumerate(importances)}
        
        if feature_importances:
            # Sort by importance
            sorted_imp = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
            metadata["feature_importances"] = dict(sorted_imp)
            
            if detail_level in ("standard", "verbose"):
                lines.append(">>> Feature Importances (top 10):")
                for name, imp in sorted_imp[:10]:
                    lines.append(f"    {name}: {imp:.4f}")
                if len(sorted_imp) > 10:
                    lines.append(f"    ... and {len(sorted_imp) - 10} more")
        elif hasattr(estimator, "coef_"):
            # Linear models - use absolute coefficients
            coef = estimator.coef_
            if coef.ndim > 1:
                coef = np.abs(coef).mean(axis=0)
            else:
                coef = np.abs(coef)
            
            if feature_names and len(feature_names) == len(coef):
                feature_importances = dict(zip(feature_names, coef))
            else:
                feature_importances = {f"feature_{i}": float(c) for i, c in enumerate(coef)}
            
            sorted_imp = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
            metadata["coefficients"] = dict(sorted_imp)
            
            if detail_level in ("standard", "verbose"):
                lines.append(">>> Coefficients (absolute, top 10):")
                for name, imp in sorted_imp[:10]:
                    lines.append(f"    {name}: {imp:.4f}")
        
        # Classes for classifiers - check pre-extracted first
        classes = data.get("classes")
        n_classes = data.get("n_classes")
        if classes is None and hasattr(estimator, "classes_"):
            classes = [str(c) for c in estimator.classes_]
            n_classes = len(classes)
        
        if classes:
            metadata["classes"] = classes
            metadata["n_classes"] = n_classes or len(classes)
            if detail_level in ("standard", "verbose"):
                lines.append(f">>> Classes ({len(classes)}): {classes[:10]}{'...' if len(classes) > 10 else ''}")
        
        # Hyperparameters - check pre-extracted first
        hyperparameters = data.get("hyperparameters", {})
        if not hyperparameters and hasattr(estimator, "get_params"):
            try:
                params = estimator.get_params(deep=False)
                # Filter out None and complex objects
                hyperparameters = {
                    k: v for k, v in params.items()
                    if v is not None and isinstance(v, (int, float, str, bool))
                }
            except Exception:
                pass
        
        if hyperparameters and detail_level in ("standard", "verbose"):
            metadata["hyperparameters"] = hyperparameters
            lines.append(">>> Hyperparameters:")
            for k, v in list(hyperparameters.items())[:15]:
                lines.append(f"    {k}: {v}")
            if len(hyperparameters) > 15:
                lines.append(f"    ... and {len(hyperparameters) - 15} more")
        
        # Training metrics (if available in payload)
        metrics_keys = ["accuracy", "precision", "recall", "f1", "mse", "rmse", "mae", "r2"]
        found_metrics = {}
        for key in metrics_keys:
            if key in data:
                found_metrics[key] = data[key]
        
        if found_metrics:
            metadata["metrics"] = found_metrics
            lines.append(">>> Training Metrics:")
            for k, v in found_metrics.items():
                if isinstance(v, float):
                    lines.append(f"    {k}: {v:.4f}")
                else:
                    lines.append(f"    {k}: {v}")
        
        # Y predictions info
        if "y_true" in data and "y_pred" in data:
            y_true = data["y_true"]
            y_pred = data["y_pred"]
            if hasattr(y_true, '__len__'):
                metadata["n_predictions"] = len(y_true)
                lines.append(f">>> Predictions: {len(y_true)} samples")
        
        # Saved model info (from saved_model_ref node)
        model_id = data.get("model_id")
        model_name = data.get("model_name")
        created_at = data.get("created_at")
        is_imported = data.get("is_imported", False)
        framework = data.get("framework")
        dataset_name = data.get("dataset_name")
        
        if model_id or model_name:
            lines.append("")
            lines.append(">>> Saved Model Info:")
            if model_name:
                metadata["model_name"] = model_name
                lines.append(f"    Name: {model_name}")
            if model_id:
                metadata["model_id"] = model_id
                lines.append(f"    ID: {model_id[:16]}...")
            if created_at:
                metadata["created_at"] = created_at
                # Format datetime nicely
                try:
                    from datetime import datetime as dt
                    dt_obj = dt.fromisoformat(created_at.replace('Z', '+00:00'))
                    lines.append(f"    Created: {dt_obj.strftime('%Y-%m-%d %H:%M')}")
                except Exception:
                    lines.append(f"    Created: {created_at}")
            if is_imported:
                metadata["is_imported"] = True
                lines.append(f"    Source: Imported")
            if framework:
                metadata["framework"] = framework
                lines.append(f"    Framework: {framework}")
            if dataset_name and dataset_name != "Imported Model":
                metadata["trained_on"] = dataset_name
                lines.append(f"    Trained On: {dataset_name}")
        
        return metadata, lines
    
    def _detect_problem_type(self, estimator: Any) -> str:
        """Detect problem type from estimator."""
        model_type = type(estimator).__name__.lower()
        
        classifier_patterns = ['classifier', 'svc', 'logistic', 'naive', 'knn']
        regressor_patterns = ['regressor', 'regression', 'svr', 'lasso', 'ridge']
        
        for pattern in classifier_patterns:
            if pattern in model_type:
                return 'classification'
        
        for pattern in regressor_patterns:
            if pattern in model_type:
                return 'regression'
        
        if hasattr(estimator, '_estimator_type'):
            return estimator._estimator_type
        
        if hasattr(estimator, 'classes_'):
            return 'classification'
        
        return 'unknown'
    
    def _extract_dataset_metadata(
        self,
        data: Any,
        detail_level: str,
        include_sample: bool,
        timestamp: str
    ) -> tuple:
        """Extract metadata from a dataset payload."""
        metadata = {
            "detected_type": "dataset",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Dataset",
            "=" * 60,
        ]
        
        # Get DataFrame
        if isinstance(data, pd.DataFrame):
            df = data
            dataset_name = "DataFrame"
        else:
            df = data.get("data")
            dataset_name = data.get("dataset_name", "DataFrame")
        
        if not isinstance(df, pd.DataFrame):
            metadata["error"] = "Invalid dataset format"
            lines.append(">>> Error: Invalid dataset format")
            return metadata, lines
        
        # Basic info
        metadata["dataset_name"] = dataset_name
        metadata["shape"] = list(df.shape)
        metadata["n_rows"] = df.shape[0]
        metadata["n_columns"] = df.shape[1]
        
        lines.append(f">>> Name: {dataset_name}")
        lines.append(f">>> Shape: ({df.shape[0]} rows, {df.shape[1]} columns)")
        
        # Memory usage
        memory_bytes = df.memory_usage(deep=True).sum()
        if memory_bytes < 1024:
            memory_str = f"{memory_bytes} B"
        elif memory_bytes < 1024 * 1024:
            memory_str = f"{memory_bytes / 1024:.1f} KB"
        else:
            memory_str = f"{memory_bytes / (1024 * 1024):.1f} MB"
        metadata["memory_usage"] = memory_str
        lines.append(f">>> Memory: {memory_str}")
        
        # Column info
        columns = list(df.columns)
        metadata["columns"] = columns
        
        if detail_level in ("standard", "verbose"):
            lines.append(f">>> Columns ({len(columns)}):")
            dtypes = df.dtypes.to_dict()
            metadata["dtypes"] = {str(k): str(v) for k, v in dtypes.items()}
            
            for col in columns[:20] if detail_level == "standard" else columns:
                dtype = str(dtypes[col])
                lines.append(f"    {col} ({dtype})")
            if len(columns) > 20 and detail_level == "standard":
                lines.append(f"    ... and {len(columns) - 20} more")
        
        # Numeric vs categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        metadata["numeric_columns"] = numeric_cols
        metadata["categorical_columns"] = categorical_cols
        
        lines.append(f">>> Numeric Columns: {len(numeric_cols)}")
        lines.append(f">>> Categorical Columns: {len(categorical_cols)}")
        
        # Missing values
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0].to_dict()
        
        if missing_cols:
            metadata["missing_values"] = missing_cols
            total_missing = sum(missing_cols.values())
            lines.append(f">>> Missing Values: {total_missing} total")
            if detail_level in ("standard", "verbose"):
                for col, count in list(missing_cols.items())[:10]:
                    pct = count / len(df) * 100
                    lines.append(f"    {col}: {count} ({pct:.1f}%)")
                if len(missing_cols) > 10:
                    lines.append(f"    ... and {len(missing_cols) - 10} more columns")
        else:
            metadata["missing_values"] = {}
            lines.append(">>> Missing Values: None")
        
        # Target column info (from payload)
        if isinstance(data, dict):
            target = data.get("target") or data.get("target_column")
            problem_type = data.get("problem_type")
            
            if target and target in df.columns:
                metadata["target_column"] = target
                lines.append(f">>> Target Column: {target}")
                
                if problem_type:
                    metadata["problem_type"] = problem_type
                    lines.append(f">>> Problem Type: {problem_type}")
                
                # Target stats
                if problem_type == "classification" or df[target].dtype == 'object':
                    unique_values = df[target].nunique()
                    metadata["target_classes"] = unique_values
                    lines.append(f">>> Target Classes: {unique_values}")
                    if detail_level == "verbose":
                        value_counts = df[target].value_counts().head(10).to_dict()
                        lines.append(">>> Class Distribution:")
                        for val, count in value_counts.items():
                            lines.append(f"    {val}: {count}")
        
        # Sample data
        if include_sample and detail_level == "verbose":
            lines.append(">>> Sample Data (first 5 rows):")
            sample = df.head(5).to_string()
            for line in sample.split('\n'):
                lines.append(f"    {line}")
        
        return metadata, lines
    
    # ==================== Phase 2: Detection Methods ====================
    
    def _is_cv_payload(self, data: Any) -> bool:
        """Check if data contains cross-validation results."""
        if isinstance(data, dict):
            return "cv_scores" in data and isinstance(data.get("cv_scores"), list)
        return False
    
    def _is_hyperparameter_tuning_payload(self, data: Any) -> bool:
        """Check if data contains hyperparameter tuning results."""
        if isinstance(data, dict):
            # Check for grid/random search markers
            has_best_params = "best_params" in data
            has_best_score = "best_score" in data
            has_cv_results = "cv_results" in data
            # Also check algorithm name patterns
            algorithm = data.get("algorithm", "")
            is_tuning = any(x in str(algorithm).lower() for x in ["gridsearch", "randomsearch", "tuning"])
            return (has_best_params and has_best_score) or has_cv_results or is_tuning
        return False
    
    def _is_feature_selection_payload(self, data: Any) -> bool:
        """Check if data contains feature selection results."""
        if isinstance(data, dict):
            # Feature selection outputs train/test with reduced features
            has_train_test = "train" in data and "test" in data
            if has_train_test:
                train = data.get("train", {})
                # Check if encoded_columns looks like selected features (shorter than original)
                return isinstance(train, dict) and "X" in train
            # Direct feature selection markers
            return "selected_features" in data or "feature_scores" in data or "feature_ranking" in data
        return False
    
    def _is_shap_payload(self, data: Any) -> bool:
        """Check if data contains SHAP explainer results."""
        if isinstance(data, dict):
            return "shap_values" in data or "feature_attributions" in data
        return False
    
    def _is_ensemble_payload(self, data: Any) -> bool:
        """Check if data contains ensemble model results."""
        if isinstance(data, dict):
            # Check for ensemble markers
            has_base_models = "base_models" in data
            algorithm = data.get("algorithm", "")
            is_ensemble_algo = any(x in str(algorithm).lower() for x in ["ensemble", "voting", "stacking"])
            # Also check estimator type
            estimator = data.get("estimator")
            if estimator is not None:
                est_type = type(estimator).__name__.lower()
                is_ensemble_type = any(x in est_type for x in ["voting", "stacking", "bagging", "adaboost"])
                return has_base_models or is_ensemble_algo or is_ensemble_type
            return has_base_models or is_ensemble_algo
        return False
    
    def _is_statistics_payload(self, data: Any) -> bool:
        """Check if data contains statistics output."""
        if isinstance(data, dict):
            # Statistics node outputs a dict with column names as keys, each containing stat values
            if "statistics" in data:
                return True
            # Check if it looks like a statistics output (nested dict with stat names)
            for key, value in data.items():
                if isinstance(value, dict):
                    stat_keys = ["mean", "median", "std", "min", "max", "variance"]
                    if any(sk in value for sk in stat_keys):
                        return True
                break  # Only check first key
        return False
    
    def _is_profiler_payload(self, data: Any) -> bool:
        """Check if data contains data profiler findings."""
        if isinstance(data, dict):
            return "findings" in data or "profiler_results" in data
        # Check for ProfilerFindings object
        return hasattr(data, 'findings') and hasattr(data, 'total_issues')
    
    # ==================== Phase 2: Extraction Methods ====================
    
    def _extract_cv_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from cross-validation results."""
        metadata = {
            "detected_type": "cross_validation",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Cross-Validation Results",
            "=" * 60,
        ]
        
        # CV scores
        cv_scores = data.get("cv_scores", [])
        metadata["cv_scores"] = cv_scores
        metadata["n_folds"] = len(cv_scores)
        
        lines.append(f">>> Folds: {len(cv_scores)}")
        
        # Mean and std
        cv_mean = data.get("cv_mean")
        cv_std = data.get("cv_std")
        
        if cv_mean is None and cv_scores:
            cv_mean = sum(cv_scores) / len(cv_scores)
        if cv_std is None and cv_scores:
            import statistics
            cv_std = statistics.stdev(cv_scores) if len(cv_scores) > 1 else 0
        
        if cv_mean is not None:
            metadata["cv_mean"] = cv_mean
            metadata["cv_std"] = cv_std
            lines.append(f">>> Mean Score: {cv_mean:.4f} (+/- {cv_std:.4f})")
        
        # Individual fold scores
        if detail_level in ("standard", "verbose"):
            lines.append(">>> Fold Scores:")
            for i, score in enumerate(cv_scores):
                lines.append(f"    Fold {i+1}: {score:.4f}")
            
            # Best/worst fold
            if cv_scores:
                best_idx = cv_scores.index(max(cv_scores))
                worst_idx = cv_scores.index(min(cv_scores))
                metadata["best_fold"] = best_idx + 1
                metadata["worst_fold"] = worst_idx + 1
                lines.append(f">>> Best Fold: {best_idx + 1} ({max(cv_scores):.4f})")
                lines.append(f">>> Worst Fold: {worst_idx + 1} ({min(cv_scores):.4f})")
        
        # Scoring metric
        algorithm = data.get("algorithm", "")
        if algorithm:
            metadata["algorithm"] = algorithm
            lines.append(f">>> Algorithm: {algorithm}")
        
        # Model info if present
        if "estimator" in data:
            est_type = type(data["estimator"]).__name__
            metadata["model_type"] = est_type
            lines.append(f">>> Model Type: {est_type}")
        
        return metadata, lines
    
    def _extract_hyperparameter_tuning_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from hyperparameter tuning results."""
        metadata = {
            "detected_type": "hyperparameter_tuning",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Hyperparameter Tuning",
            "=" * 60,
        ]
        
        # Determine tuning method
        algorithm = data.get("algorithm", "")
        if "grid" in algorithm.lower():
            method = "GridSearchCV"
        elif "random" in algorithm.lower():
            method = "RandomizedSearchCV"
        else:
            method = "Hyperparameter Search"
        
        metadata["method"] = method
        lines.append(f">>> Method: {method}")
        
        # Best score
        best_score = data.get("best_score")
        if best_score is not None:
            metadata["best_score"] = best_score
            lines.append(f">>> Best Score: {best_score:.4f}")
        
        # Best parameters
        best_params = data.get("best_params", {})
        if best_params:
            metadata["best_params"] = best_params
            lines.append(">>> Best Parameters:")
            for k, v in best_params.items():
                lines.append(f"    {k}: {v}")
        
        # CV results if available
        cv_results = data.get("cv_results")
        if cv_results and detail_level == "verbose":
            metadata["n_candidates"] = len(cv_results.get("params", []))
            lines.append(f">>> Total Candidates Evaluated: {metadata['n_candidates']}")
        
        # Search space info from param_grid if available
        param_grid = data.get("param_grid")
        if param_grid and detail_level in ("standard", "verbose"):
            metadata["param_grid"] = param_grid
            lines.append(">>> Search Space:")
            for k, v in param_grid.items():
                lines.append(f"    {k}: {v}")
        
        # Model info
        if "estimator" in data:
            est_type = type(data["estimator"]).__name__
            metadata["model_type"] = est_type
            lines.append(f">>> Best Model Type: {est_type}")
        
        return metadata, lines
    
    def _extract_feature_selection_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from feature selection results."""
        metadata = {
            "detected_type": "feature_selection",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Feature Selection Results",
            "=" * 60,
        ]
        
        # Check for train/test split output
        train_data = data.get("train", {})
        test_data = data.get("test", {})
        
        if isinstance(train_data, dict) and "X" in train_data:
            X_train = train_data.get("X")
            if hasattr(X_train, 'shape'):
                n_selected = X_train.shape[1]
                metadata["n_selected_features"] = n_selected
                lines.append(f">>> Selected Features: {n_selected}")
            
            # Get feature names
            feature_names = train_data.get("encoded_columns", [])
            if not feature_names and hasattr(X_train, 'columns'):
                feature_names = list(X_train.columns)
            
            if feature_names:
                metadata["selected_features"] = feature_names
                lines.append(">>> Feature Names:")
                for i, name in enumerate(feature_names[:15]):
                    lines.append(f"    {i+1}. {name}")
                if len(feature_names) > 15:
                    lines.append(f"    ... and {len(feature_names) - 15} more")
        
        # Direct feature selection markers
        if "selected_features" in data:
            selected = data["selected_features"]
            metadata["selected_features"] = selected
            metadata["n_selected_features"] = len(selected)
            lines.append(f">>> Selected Features: {len(selected)}")
            if detail_level in ("standard", "verbose"):
                for i, name in enumerate(selected[:15]):
                    lines.append(f"    {i+1}. {name}")
        
        # Feature scores if available
        if "feature_scores" in data:
            scores = data["feature_scores"]
            metadata["feature_scores"] = scores
            lines.append(">>> Feature Scores:")
            if isinstance(scores, dict):
                sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                for name, score in sorted_scores[:10]:
                    lines.append(f"    {name}: {score:.4f}")
        
        # Method info
        method = data.get("selection_method") or data.get("method")
        if method:
            metadata["method"] = method
            lines.append(f">>> Method: {method}")
        
        return metadata, lines
    
    def _extract_shap_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from SHAP explainer results."""
        metadata = {
            "detected_type": "shap_explainer",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: SHAP Explainer Results",
            "=" * 60,
        ]
        
        # SHAP values
        shap_values = data.get("shap_values")
        if shap_values is not None:
            if hasattr(shap_values, 'shape'):
                metadata["shap_shape"] = list(shap_values.shape)
                lines.append(f">>> SHAP Values Shape: {shap_values.shape}")
        
        # Feature attributions (mean absolute SHAP)
        feature_attributions = data.get("feature_attributions", {})
        if feature_attributions:
            metadata["feature_attributions"] = feature_attributions
            sorted_attr = sorted(feature_attributions.items(), key=lambda x: abs(x[1]), reverse=True)
            
            lines.append(">>> Top Feature Attributions:")
            for name, attr in sorted_attr[:10]:
                lines.append(f"    {name}: {attr:.4f}")
            if len(sorted_attr) > 10:
                lines.append(f"    ... and {len(sorted_attr) - 10} more")
        
        # Base value
        base_value = data.get("base_value") or data.get("expected_value")
        if base_value is not None:
            metadata["base_value"] = float(base_value) if not isinstance(base_value, (list, np.ndarray)) else base_value
            lines.append(f">>> Base Value: {base_value}")
        
        # Explainer type
        explainer_type = data.get("explainer_type")
        if explainer_type:
            metadata["explainer_type"] = explainer_type
            lines.append(f">>> Explainer Type: {explainer_type}")
        
        # Sample size
        sample_size = data.get("sample_size")
        if sample_size:
            metadata["sample_size"] = sample_size
            lines.append(f">>> Sample Size: {sample_size}")
        
        return metadata, lines
    
    def _extract_ensemble_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from ensemble model results."""
        metadata = {
            "detected_type": "ensemble",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Ensemble Model",
            "=" * 60,
        ]
        
        # Ensemble type
        algorithm = data.get("algorithm", "")
        estimator = data.get("estimator")
        
        if estimator:
            est_type = type(estimator).__name__
            metadata["ensemble_type"] = est_type
            lines.append(f">>> Ensemble Type: {est_type}")
        elif algorithm:
            metadata["ensemble_type"] = algorithm
            lines.append(f">>> Ensemble Type: {algorithm}")
        
        # Base models
        base_models = data.get("base_models", [])
        if base_models:
            metadata["base_models"] = base_models
            metadata["n_base_models"] = len(base_models)
            lines.append(f">>> Base Models ({len(base_models)}):")
            for model_name in base_models:
                lines.append(f"    - {model_name}")
        
        # Try to get base models from estimator
        if estimator and not base_models:
            if hasattr(estimator, 'estimators_'):
                base_models = [type(e).__name__ for e in estimator.estimators_]
                metadata["base_models"] = base_models
                metadata["n_base_models"] = len(base_models)
                lines.append(f">>> Base Models ({len(base_models)}):")
                for model_name in base_models[:10]:
                    lines.append(f"    - {model_name}")
                if len(base_models) > 10:
                    lines.append(f"    ... and {len(base_models) - 10} more")
        
        # Voting type for VotingClassifier/Regressor
        if estimator and hasattr(estimator, 'voting'):
            metadata["voting"] = estimator.voting
            lines.append(f">>> Voting Strategy: {estimator.voting}")
        
        # Weights if available
        if estimator and hasattr(estimator, 'weights') and estimator.weights:
            metadata["weights"] = list(estimator.weights)
            lines.append(f">>> Weights: {estimator.weights}")
        
        # Problem type
        problem_type = data.get("problem_type")
        if problem_type:
            metadata["problem_type"] = problem_type
            lines.append(f">>> Problem Type: {problem_type}")
        
        return metadata, lines
    
    def _extract_statistics_metadata(
        self,
        data: Dict[str, Any],
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from statistics output."""
        metadata = {
            "detected_type": "statistics",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Statistics Results",
            "=" * 60,
        ]
        
        # Get statistics dict
        stats = data.get("statistics", data)
        
        if isinstance(stats, dict):
            # Count columns with stats
            stat_columns = [k for k, v in stats.items() if isinstance(v, dict)]
            metadata["n_columns"] = len(stat_columns)
            lines.append(f">>> Columns Analyzed: {len(stat_columns)}")
            
            # List available statistics methods
            if stat_columns:
                first_col_stats = stats[stat_columns[0]]
                if isinstance(first_col_stats, dict):
                    methods = list(first_col_stats.keys())
                    metadata["methods"] = methods
                    lines.append(f">>> Statistics Methods: {', '.join(methods[:10])}")
            
            # Show stats for each column
            if detail_level in ("standard", "verbose"):
                lines.append(">>> Column Statistics:")
                for col_name in stat_columns[:10]:
                    col_stats = stats[col_name]
                    if isinstance(col_stats, dict):
                        lines.append(f"    {col_name}:")
                        for stat_name, stat_value in list(col_stats.items())[:5]:
                            if isinstance(stat_value, float):
                                lines.append(f"        {stat_name}: {stat_value:.4f}")
                            else:
                                lines.append(f"        {stat_name}: {stat_value}")
                        if len(col_stats) > 5:
                            lines.append(f"        ... and {len(col_stats) - 5} more stats")
                
                if len(stat_columns) > 10:
                    lines.append(f"    ... and {len(stat_columns) - 10} more columns")
        
        return metadata, lines
    
    def _extract_profiler_metadata(
        self,
        data: Any,
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract metadata from data profiler findings."""
        metadata = {
            "detected_type": "data_profiler",
            "extraction_time": timestamp,
        }
        
        lines = [
            f"[{timestamp}] Extract: Data Profiler Findings",
            "=" * 60,
        ]
        
        # Handle dict or ProfilerFindings object
        if isinstance(data, dict):
            findings = data.get("findings", [])
            total_issues = data.get("total_issues", len(findings))
        elif hasattr(data, 'findings'):
            findings = data.findings
            total_issues = getattr(data, 'total_issues', len(findings))
        else:
            findings = []
            total_issues = 0
        
        metadata["total_issues"] = total_issues
        lines.append(f">>> Total Issues Found: {total_issues}")
        
        if findings:
            # Group by issue type
            issue_types = {}
            for finding in findings:
                if hasattr(finding, 'issue_type'):
                    itype = finding.issue_type
                elif isinstance(finding, dict):
                    itype = finding.get('issue_type', 'UNKNOWN')
                else:
                    itype = 'UNKNOWN'
                issue_types[itype] = issue_types.get(itype, 0) + 1
            
            metadata["issue_types"] = issue_types
            lines.append(">>> Issue Types:")
            for itype, count in sorted(issue_types.items(), key=lambda x: x[1], reverse=True):
                lines.append(f"    {itype}: {count}")
            
            # Separate leakage findings
            leakage_count = issue_types.get("DATA_LEAKAGE", 0)
            if leakage_count > 0:
                metadata["leakage_detected"] = True
                metadata["leakage_count"] = leakage_count
                lines.append(f">>> DATA LEAKAGE DETECTED: {leakage_count} potential leakage issues")
            
            # Show detailed findings in verbose mode
            if detail_level == "verbose":
                lines.append(">>> Detailed Findings:")
                for i, finding in enumerate(findings[:20]):
                    if hasattr(finding, 'column'):
                        col = finding.column
                        itype = finding.issue_type
                        severity = getattr(finding, 'severity', 'UNKNOWN')
                    elif isinstance(finding, dict):
                        col = finding.get('column', 'N/A')
                        itype = finding.get('issue_type', 'UNKNOWN')
                        severity = finding.get('severity', 'UNKNOWN')
                    else:
                        continue
                    lines.append(f"    {i+1}. [{severity}] {col}: {itype}")
                
                if len(findings) > 20:
                    lines.append(f"    ... and {len(findings) - 20} more findings")
        else:
            lines.append(">>> No issues detected")
            metadata["clean"] = True
        
        return metadata, lines
    
    def _extract_unknown_metadata(
        self,
        data: Any,
        detail_level: str,
        timestamp: str
    ) -> tuple:
        """Extract basic metadata from unknown data types."""
        metadata = {
            "detected_type": "unknown",
            "extraction_time": timestamp,
            "python_type": type(data).__name__,
        }
        
        lines = [
            f"[{timestamp}] Extract: Unknown Type",
            "=" * 60,
            f">>> Python Type: {type(data).__name__}",
        ]
        
        # Handle common types
        if isinstance(data, dict):
            metadata["n_keys"] = len(data)
            metadata["keys"] = list(data.keys())[:20]
            lines.append(f">>> Dict with {len(data)} keys")
            if detail_level in ("standard", "verbose"):
                lines.append(">>> Keys:")
                for key in list(data.keys())[:15]:
                    lines.append(f"    {key}")
                if len(data) > 15:
                    lines.append(f"    ... and {len(data) - 15} more")
        
        elif isinstance(data, (list, tuple)):
            metadata["length"] = len(data)
            lines.append(f">>> Length: {len(data)}")
            if data and detail_level in ("standard", "verbose"):
                item_types = list(set(type(x).__name__ for x in data[:10]))
                metadata["item_types"] = item_types
                lines.append(f">>> Item Types: {item_types}")
        
        elif isinstance(data, pd.DataFrame):
            # Shouldn't reach here, but handle anyway
            return self._extract_dataset_metadata(data, detail_level, False, timestamp)
        
        elif hasattr(data, '__dict__'):
            # Object with attributes
            attrs = [k for k in dir(data) if not k.startswith('_')][:20]
            metadata["attributes"] = attrs
            lines.append(f">>> Object with {len(attrs)} public attributes")
            
            # Check if sklearn-compatible
            has_fit = hasattr(data, 'fit')
            has_predict = hasattr(data, 'predict')
            if has_fit and has_predict:
                metadata["sklearn_compatible"] = True
                lines.append(">>> Sklearn Compatible: Yes (has fit/predict)")
            
            if detail_level in ("standard", "verbose"):
                lines.append(">>> Attributes:")
                for attr in attrs[:10]:
                    lines.append(f"    {attr}")
                if len(attrs) > 10:
                    lines.append(f"    ... and {len(attrs) - 10} more")
        
        else:
            # Primitive or other type
            str_repr = str(data)
            if len(str_repr) > 200:
                str_repr = str_repr[:197] + "..."
            metadata["value_repr"] = str_repr
            lines.append(f">>> Value: {str_repr}")
        
        return metadata, lines
    
    def is_paused(self) -> bool:
        """Check if pipeline execution is paused at a breakpoint."""
        return self._paused
    
    def get_pause_node_id(self) -> Optional[str]:
        """Get the node ID where execution is paused."""
        return self._pause_node_id
    
    def request_resume(self) -> None:
        """Request to resume pipeline execution from breakpoint.
        
        Clears the pause state so the next run continues past the breakpoint.
        """
        self._paused = False
        self._pause_node_id = None
        self._pause_state = None
        self._resume_requested = True
    
    def clear_pause_state(self) -> None:
        """Clear all pause-related state. Call before starting a new pipeline run."""
        self._paused = False
        self._pause_node_id = None
        self._pause_state = None
        self._resume_requested = False
    
    # Phase 5: Production Features - System Integration
    
    def _exec_file_io(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute File I/O node - read/write files."""
        operation = instance.properties.get("operation", "read")
        file_path = instance.properties.get("file_path", "")
        file_format = instance.properties.get("file_format", "csv")
        
        if not file_path:
            raise ValueError("File I/O node requires file_path property")
        
        if operation == "read":
            # Read file
            try:
                if file_format == "csv":
                    df = pd.read_csv(file_path)
                elif file_format == "json":
                    df = pd.read_json(file_path)
                elif file_format == "excel":
                    df = pd.read_excel(file_path)
                elif file_format == "parquet":
                    df = pd.read_parquet(file_path)
                else:
                    raise ValueError(f"Unsupported file format: {file_format}")
                
                return NodeExecutionResult(
                    outputs={
                        "data": {
                            "data": df,
                            "dataset_id": None,
                            "dataset_name": file_path,
                        }
                    }
                )
            except Exception as e:
                raise ValueError(f"Failed to read file: {e}")
        
        elif operation == "write":
            # Write file
            data = inputs.get("data")
            if data is None:
                raise ValueError("File I/O write operation requires input data")
            
            df = data.get("data") if isinstance(data, dict) else data
            if not isinstance(df, pd.DataFrame):
                raise ValueError("File I/O write operation requires DataFrame input")
            
            try:
                if file_format == "csv":
                    df.to_csv(file_path, index=False)
                elif file_format == "json":
                    df.to_json(file_path, orient="records", indent=2)
                elif file_format == "excel":
                    df.to_excel(file_path, index=False)
                elif file_format == "parquet":
                    df.to_parquet(file_path, index=False)
                else:
                    raise ValueError(f"Unsupported file format: {file_format}")
                
                return NodeExecutionResult(outputs={"data": data})
            except Exception as e:
                raise ValueError(f"Failed to write file: {e}")
        
        elif operation == "append":
            # Append to file
            data = inputs.get("data")
            if data is None:
                raise ValueError("File I/O append operation requires input data")
            
            df = data.get("data") if isinstance(data, dict) else data
            if not isinstance(df, pd.DataFrame):
                raise ValueError("File I/O append operation requires DataFrame input")
            
            try:
                if file_format == "csv":
                    df.to_csv(file_path, mode="a", header=False, index=False)
                elif file_format == "json":
                    # For JSON, we'd need to read, append, and write
                    existing_df = pd.read_json(file_path) if pd.io.common.file_exists(file_path) else pd.DataFrame()
                    combined_df = pd.concat([existing_df, df], ignore_index=True)
                    combined_df.to_json(file_path, orient="records", indent=2)
                else:
                    raise ValueError(f"Append not supported for format: {file_format}")
                
                return NodeExecutionResult(outputs={"data": data})
            except Exception as e:
                raise ValueError(f"Failed to append to file: {e}")
        
        else:
            raise ValueError(f"Unsupported operation: {operation}")
    
    def _exec_database(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Database node - execute SQL queries."""
        db_type = instance.properties.get("db_type", "sqlite")
        connection_string = instance.properties.get("connection_string", "")
        query = instance.properties.get("query", "")
        
        if not query:
            raise ValueError("Database node requires query property")
        
        try:
            if db_type == "sqlite":
                if not connection_string:
                    raise ValueError("SQLite requires connection_string (file path)")
                import sqlite3
                conn = sqlite3.connect(connection_string)
                df = pd.read_sql_query(query, conn)
                conn.close()
            elif db_type == "postgresql":
                if not connection_string:
                    raise ValueError("PostgreSQL requires connection_string")
                try:
                    import psycopg2  # type: ignore
                    from sqlalchemy import create_engine  # type: ignore
                    engine = create_engine(connection_string)
                    df = pd.read_sql_query(query, engine)
                    engine.dispose()
                except ImportError:
                    raise ValueError("PostgreSQL support requires psycopg2 and sqlalchemy packages")
            elif db_type == "mysql":
                if not connection_string:
                    raise ValueError("MySQL requires connection_string")
                try:
                    from sqlalchemy import create_engine  # type: ignore
                    engine = create_engine(connection_string)
                    df = pd.read_sql_query(query, engine)
                    engine.dispose()
                except ImportError:
                    raise ValueError("MySQL support requires sqlalchemy and mysql-connector packages")
            else:
                raise ValueError(f"Unsupported database type: {db_type}")
            
            return NodeExecutionResult(
                outputs={
                    "data": {
                        "data": df,
                        "dataset_id": None,
                        "dataset_name": f"Database Query Result",
                    }
                }
            )
        except Exception as e:
            raise ValueError(f"Database query failed: {e}")
    
    def _exec_api_call(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute API Call node - make HTTP requests."""
        url = instance.properties.get("url", "")
        method = instance.properties.get("method", "GET")
        headers_str = instance.properties.get("headers", "{}")
        body = instance.properties.get("body", "")
        
        if not url:
            raise ValueError("API Call node requires url property")
        
        try:
            import requests
            
            # Parse headers
            headers = {}
            if headers_str:
                try:
                    headers = json.loads(headers_str)
                except json.JSONDecodeError:
                    # Try to parse as simple key:value pairs
                    for line in headers_str.split("\n"):
                        if ":" in line:
                            key, value = line.split(":", 1)
                            headers[key.strip()] = value.strip()
            
            # Make request
            if method.upper() == "GET":
                response = requests.get(url, headers=headers, timeout=30)
            elif method.upper() == "POST":
                body_data = json.loads(body) if body else {}
                response = requests.post(url, json=body_data, headers=headers, timeout=30)
            elif method.upper() == "PUT":
                body_data = json.loads(body) if body else {}
                response = requests.put(url, json=body_data, headers=headers, timeout=30)
            elif method.upper() == "DELETE":
                response = requests.delete(url, headers=headers, timeout=30)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")
            
            response.raise_for_status()
            
            # Try to parse as JSON, fallback to text
            try:
                response_data = response.json()
            except json.JSONDecodeError:
                response_data = response.text
            
            # Convert to DataFrame if it's a list of dicts
            if isinstance(response_data, list) and len(response_data) > 0 and isinstance(response_data[0], dict):
                df = pd.DataFrame(response_data)
                return NodeExecutionResult(
                    outputs={
                        "response": {
                            "data": df,
                            "dataset_id": None,
                            "dataset_name": "API Response",
                        }
                    }
                )
            else:
                return NodeExecutionResult(
                    outputs={
                        "response": response_data
                    }
                )
        except ImportError:
            raise ValueError("API Call node requires requests package. Install with: pip install requests")
        except Exception as e:
            raise ValueError(f"API call failed: {e}")

    # Phase 1: Professional ML Node Executions
    
    def _exec_feature_encoder(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Feature Encoder: encodes categorical columns. Single dataframe path can cause leakage if data is later split."""
        df_input = inputs.get("dataframe", {})
        if not isinstance(df_input, dict) or "data" not in df_input:
            raise ValueError("Feature Encoder requires a dataframe input")
        
        logging.getLogger(__name__).warning(
            "Feature Encoder received a single dataframe. Vocabulary/encoding is learned from it. "
            "If this data is later split into train/test, that causes data leakage. "
            "Prefer using Categorical Feature Encoding with train and test inputs for leakage-free pipelines."
        )
        df = df_input["data"].copy()
        encoding_method = instance.properties.get("encoding_method", "one_hot")
        columns_to_encode = instance.properties.get("columns", "").split(",")
        columns_to_encode = [col.strip() for col in columns_to_encode if col.strip()]
        handle_unknown = instance.properties.get("handle_unknown", "error")
        
        if not columns_to_encode:
            # Auto-detect categorical columns
            columns_to_encode = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if not columns_to_encode:
            return NodeExecutionResult(outputs={"dataframe": df_input})
        
        if encoding_method == "one_hot":
            encoder = OneHotEncoder(sparse_output=False, handle_unknown=handle_unknown, drop='first')
            encoded = encoder.fit_transform(df[columns_to_encode])
            encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(columns_to_encode))
            df = df.drop(columns=columns_to_encode)
            df = pd.concat([df, encoded_df], axis=1)
        elif encoding_method == "label":
            encoder = LabelEncoder()
            for col in columns_to_encode:
                df[col] = encoder.fit_transform(df[col].astype(str))
        elif encoding_method == "ordinal":
            encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            df[columns_to_encode] = encoder.fit_transform(df[columns_to_encode])
        else:
            raise ValueError(f"Unknown encoding method: {encoding_method}")
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df,
                    "target": df_input.get("target"),
                    "problem_type": df_input.get("problem_type"),
                }
            }
        )
    
    def _exec_feature_selector(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute feature selector node."""
        train_input = inputs.get("train", {})
        test_input = inputs.get("test", {})
        
        if not isinstance(train_input, dict) or "X" not in train_input:
            raise ValueError("Feature Selector requires train input with X")
        
        X_train = train_input["X"]
        y_train = train_input["y"]
        X_test = test_input.get("X", X_train.iloc[:0].copy()) if isinstance(test_input, dict) else X_train.iloc[:0].copy()
        problem_type = train_input.get("problem_type", "classification")
        
        method = instance.properties.get("method", "selectkbest")
        k = int(instance.properties.get("k", "10"))
        
        if method == "variance_threshold":
            selector = VarianceThreshold(threshold=float(instance.properties.get("threshold", "0.0")))
            X_train_selected = pd.DataFrame(selector.fit_transform(X_train), columns=X_train.columns[selector.get_support()])
            X_test_selected = pd.DataFrame(selector.transform(X_test), columns=X_test.columns[selector.get_support()])
        elif method == "selectkbest":
            score_func = f_classif if problem_type == "classification" else f_regression
            selector = SelectKBest(score_func=score_func, k=min(k, X_train.shape[1]))
            X_train_selected = pd.DataFrame(selector.fit_transform(X_train, y_train), columns=X_train.columns[selector.get_support()])
            X_test_selected = pd.DataFrame(selector.transform(X_test), columns=X_test.columns[selector.get_support()])
        elif method == "rfe":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            base_estimator = RandomForestClassifier(n_estimators=50, random_state=42) if problem_type == "classification" else RandomForestRegressor(n_estimators=50, random_state=42)
            selector = RFE(estimator=base_estimator, n_features_to_select=min(k, X_train.shape[1]))
            X_train_selected = pd.DataFrame(selector.fit_transform(X_train, y_train), columns=X_train.columns[selector.get_support()])
            X_test_selected = pd.DataFrame(selector.transform(X_test), columns=X_test.columns[selector.get_support()])
        elif method == "selectfrommodel":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            base_estimator = RandomForestClassifier(n_estimators=50, random_state=42) if problem_type == "classification" else RandomForestRegressor(n_estimators=50, random_state=42)
            selector = SelectFromModel(base_estimator, max_features=k)
            X_train_selected = pd.DataFrame(selector.fit_transform(X_train, y_train), columns=X_train.columns[selector.get_support()])
            X_test_selected = pd.DataFrame(selector.transform(X_test), columns=X_test.columns[selector.get_support()])
        else:
            raise ValueError(f"Unknown feature selection method: {method}")
        
        return NodeExecutionResult(
            outputs={
                "train": {
                    "X": X_train_selected,
                    "y": y_train,
                    "problem_type": problem_type,
                },
                "test": {
                    "X": X_test_selected,
                    "y": test_input.get("y", y_train.iloc[:0] if hasattr(y_train, 'iloc') else []),
                    "y_true": test_input.get("y_true", test_input.get("y", y_train.iloc[:0] if hasattr(y_train, 'iloc') else [])),
                    "problem_type": problem_type,
                }
            }
        )
    
    def _exec_hyperparameter_tuner(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute hyperparameter tuner node. Requires Target Feature and Base Model (properties)."""
        train_input = inputs.get("train", {})
        test_input = inputs.get("test", {})
        if not isinstance(train_input, dict) or "X" not in train_input:
            raise ValueError("Hyperparameter Tuner requires train input")
        
        target_column = instance.properties.get("target_column") or instance.properties.get("target_feature") or ""
        if not target_column or not isinstance(target_column, str):
            raise ValueError(
                "Hyperparameter Tuner requires a Target Feature. "
                "Select the target column in the node's Target Feature dropdown."
            )

        X_train = train_input["X"]
        y_train = train_input.get("y")
        payload_target = train_input.get("target") or train_input.get("target_column")
        if y_train is None and target_column in getattr(X_train, "columns", []):
            y_train = X_train[target_column]
            X_train = X_train.drop(columns=[target_column])
        elif y_train is None and payload_target and getattr(X_train, "columns", None) and payload_target in X_train.columns:
            y_train = X_train[payload_target]
            X_train = X_train.drop(columns=[payload_target])
        elif y_train is None:
            raise ValueError(
                f"Target feature '{target_column}' not found in train data. "
                "Ensure the selected target column exists in the training data."
            )

        X_test = test_input.get("X", X_train.iloc[:0].copy()) if isinstance(test_input, dict) else X_train.iloc[:0].copy()
        # Ensure test features match train: drop target if present so predict() sees same columns as fit()
        if hasattr(X_test, "columns") and target_column in X_test.columns:
            X_test = X_test.drop(columns=[target_column])
        y_test = None
        if isinstance(test_input, dict):
            y_test = test_input.get("y_true") or test_input.get("y")
        if y_test is None and hasattr(y_train, "iloc"):
            y_test = y_train.iloc[:0] if hasattr(y_train, "iloc") else []
        problem_type = train_input.get("problem_type", "classification")
        
        model_type = instance.properties.get("base_model", "random_forest")
        tuning_method = instance.properties.get("tuning_method", "grid_search")
        cv_folds = int(instance.properties.get("cv_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy" if problem_type == "classification" else "r2")
        
        model = self._create_base_model(model_type, problem_type, {})
        param_grid = self._get_default_param_grid(model_type, problem_type)
        
        if tuning_method == "grid_search":
            search = GridSearchCV(model, param_grid, cv=cv_folds, scoring=scoring, n_jobs=-1)
        elif tuning_method == "random_search":
            n_iter = int(instance.properties.get("n_iter", "20"))
            search = RandomizedSearchCV(model, param_grid, n_iter=n_iter, cv=cv_folds, scoring=scoring, n_jobs=-1, random_state=42)
        else:
            raise ValueError(f"Unknown tuning method: {tuning_method}")
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        predictions = best_model.predict(X_test)
        best_params = search.best_params_
        
        return NodeExecutionResult(
            outputs={
                "model": {
                    "estimator": best_model,
                    "X_test": X_test,
                    "y_true": y_test,
                    "predictions": predictions,
                    "problem_type": problem_type,
                    "algorithm": f"{model_type}_tuned",
                    "best_params": best_params,
                },
                "best_params": best_params,
                "parameters": best_params,
            }
        )
    
    def _get_default_param_grid(self, model_type: str, problem_type: str) -> Dict[str, List]:
        """Get default parameter grid for hyperparameter tuning."""
        if model_type == "random_forest":
            return {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20, 30],
                "min_samples_split": [2, 5, 10],
            }
        elif model_type == "svm":
            return {
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                "kernel": ["rbf", "linear", "poly"] if problem_type == "classification" else ["rbf", "linear"],
            }
        elif model_type == "logistic_regression":
            return {
                "C": [0.1, 1, 10, 100],
                "max_iter": [100, 500, 1000],
                "solver": ["lbfgs", "liblinear", "sag"],
            }
        elif model_type == "linear_regression":
            return {
                "fit_intercept": [True, False],
                "normalize": [True, False],
            }
        elif model_type == "gradient_boosting":
            return {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1, 0.2],
            }
        elif model_type == "adaboost":
            return {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.1, 1.0],
            }
        elif model_type == "knn":
            return {
                "n_neighbors": [3, 5, 7, 9, 11],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan", "minkowski"],
            }
        elif model_type == "naive_bayes":
            return {
                "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
            }
        elif model_type == "linear_regression":
            # Return hyperparameters for linear regression (including polynomial case)
            return {
                "degree": [1, 2, 3, 4],
                "solver": ["normal", "sgd"],
                "regularization": ["none", "l1", "l2", "elasticnet"],
                "alpha": [0.01, 0.1, 1.0, 10.0],
                "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
                "fit_intercept": [True, False],
            }
        elif model_type == "kmeans":
            return {
                "n_clusters": [2, 3, 4, 5, 6, 7, 8],
                "init": ["k-means++", "random"],
                "n_init": [10, 20],
            }
        elif model_type == "xgboost":
            return {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 6, 10],
                "learning_rate": [0.01, 0.1, 0.2],
                "random_state": [42],
            }
        elif model_type == "lightgbm":
            return {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 6, -1],
                "learning_rate": [0.01, 0.1, 0.2],
                "random_state": [42],
            }
        elif model_type == "catboost":
            return {
                "iterations": [50, 100, 200],
                "depth": [3, 6, 10],
                "learning_rate": [0.01, 0.1, 0.2],
                "random_seed": [42],
            }
        else:
            return {}
    
    def _exec_cross_validator(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute cross validator node."""
        model_input = inputs.get("model", {})
        train_input = inputs.get("train", {})
        
        if not isinstance(model_input, dict) or "estimator" not in model_input:
            raise ValueError("Cross Validator requires a model input")
        if not isinstance(train_input, dict) or "X" not in train_input:
            raise ValueError("Cross Validator requires train input")
        
        model = model_input["estimator"]
        X_train = train_input["X"]
        y_train = train_input["y"]
        problem_type = train_input.get("problem_type", "classification")
        
        cv_method = instance.properties.get("cv_method", "kfold")
        n_folds = int(instance.properties.get("n_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy" if problem_type == "classification" else "r2")
        
        if cv_method == "kfold":
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        elif cv_method == "stratified":
            if problem_type == "classification":
                cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
            else:
                cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        
        return NodeExecutionResult(
            outputs={
                "cv_scores": {
                    "mean": float(scores.mean()),
                    "std": float(scores.std()),
                    "scores": scores.tolist(),
                }
            }
        )
    
    def _exec_xgboost(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute XGBoost node."""
        try:
            import xgboost as xgb
        except ImportError:
            raise ValueError("XGBoost requires xgboost package. Install with: pip install xgboost")
        
        train_input = inputs.get("train")
        test_input = inputs.get("test")
        
        if train_input is None:
            raise ValueError("XGBoost requires train input")
        effective = self._effective_params(instance, inputs)
        X_train, y_train, detected_problem_type, target_col = self._prepare_model_data(instance, train_input)
        
        if y_train is None:
            raise ValueError("Target column not found in training data")
            
        if test_input:
            X_test, y_test, _, _ = self._prepare_model_data(instance, test_input, target_col=target_col, is_test=True)
        else:
            X_test = X_train.iloc[:0].copy()
            y_test = y_train.iloc[:0].copy()
        
        # Use explicit regression checkbox from node properties, fallback to detected or auto-detect
        is_regression = effective.get("regression", "false") == "true"
        if is_regression:
            problem_type = "regression"
        elif detected_problem_type:
            problem_type = detected_problem_type
        else:
            unique_values = len(y_train.unique())
            problem_type = "classification" if unique_values <= 20 or y_train.dtype == "object" else "regression"
        
        n_estimators = int(effective.get("n_estimators", "100"))
        max_depth = int(effective.get("max_depth", "6")) if effective.get("max_depth") else 6
        learning_rate = float(effective.get("learning_rate", "0.1"))
        random_state = int(effective.get("random_state", "42"))
        
        if problem_type == "classification":
            model = xgb.XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state)
        else:
            model = xgb.XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state)
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        model_payload = {
            "estimator": model,
            "X_test": X_test,
            "y_true": y_test,
            "y_pred": predictions,
            "problem_type": problem_type,
            "dataset_id": train_input.get("dataset_id") or (test_input.get("dataset_id") if isinstance(test_input, dict) else None),
            "dataset_name": train_input.get("dataset_name") or (test_input.get("dataset_name") if isinstance(test_input, dict) else None),
            "raw_schema": train_input.get("raw_schema"),
            "encoded_columns": train_input.get("encoded_columns") or [],
            "preprocessors": train_input.get("preprocessors", []),
            "algorithm": "XGBoost",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "XGBoost")
        
        return NodeExecutionResult(
            outputs={
                "model": model_payload,
                "predictions": predictions,
            }
        )
    
    def _exec_lightgbm(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute LightGBM node."""
        try:
            import lightgbm as lgb
        except ImportError:
            raise ValueError("LightGBM requires lightgbm package. Install with: pip install lightgbm")
        
        train_input = inputs.get("train")
        test_input = inputs.get("test")
        
        if train_input is None:
            raise ValueError("LightGBM requires train input")
        effective = self._effective_params(instance, inputs)
        X_train, y_train, detected_problem_type, target_col = self._prepare_model_data(instance, train_input)
        
        if y_train is None:
            raise ValueError("Target column not found in training data")
            
        if test_input:
            X_test, y_test, _, _ = self._prepare_model_data(instance, test_input, target_col=target_col, is_test=True)
        else:
            X_test = X_train.iloc[:0].copy()
            y_test = y_train.iloc[:0].copy()
        
        # Use explicit regression checkbox from node properties, fallback to detected or auto-detect
        is_regression = effective.get("regression", "false") == "true"
        if is_regression:
            problem_type = "regression"
        elif detected_problem_type:
            problem_type = detected_problem_type
        else:
            unique_values = len(y_train.unique())
            problem_type = "classification" if unique_values <= 20 or y_train.dtype == "object" else "regression"
        
        n_estimators = int(effective.get("n_estimators", "100"))
        max_depth = int(effective.get("max_depth", "-1")) if effective.get("max_depth") else -1
        learning_rate = float(effective.get("learning_rate", "0.1"))
        random_state = int(effective.get("random_state", "42"))
        
        if problem_type == "classification":
            model = lgb.LGBMClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state, verbose=-1)
        else:
            model = lgb.LGBMRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state, verbose=-1)
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        model_payload = {
                    "estimator": model,
                    "X_test": X_test,
                    "y_true": y_test,
            "y_pred": predictions,
                    "problem_type": problem_type,
            "dataset_id": train_input.get("dataset_id") or (test_input.get("dataset_id") if isinstance(test_input, dict) else None),
            "dataset_name": train_input.get("dataset_name") or (test_input.get("dataset_name") if isinstance(test_input, dict) else None),
            "raw_schema": train_input.get("raw_schema"),
            "encoded_columns": train_input.get("encoded_columns") or [],
            "preprocessors": train_input.get("preprocessors", []),
                    "algorithm": "LightGBM",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "LightGBM")
        
        return NodeExecutionResult(
            outputs={
                "model": model_payload,
                "predictions": predictions,
            }
        )
    
    def _exec_catboost(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute CatBoost node."""
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except ImportError:
            raise ValueError("CatBoost requires catboost package. Install with: pip install catboost")
        
        train_input = inputs.get("train")
        test_input = inputs.get("test")
        
        if train_input is None:
            raise ValueError("CatBoost requires train input")
        effective = self._effective_params(instance, inputs)
        X_train, y_train, detected_problem_type, target_col = self._prepare_model_data(instance, train_input)
        
        if y_train is None:
            raise ValueError("Target column not found in training data")
            
        if test_input:
            X_test, y_test, _, _ = self._prepare_model_data(instance, test_input, target_col=target_col, is_test=True)
        else:
            X_test = X_train.iloc[:0].copy()
            y_test = y_train.iloc[:0].copy()
        
        # Use explicit regression checkbox from node properties, fallback to detected or auto-detect
        is_regression = effective.get("regression", "false") == "true"
        if is_regression:
            problem_type = "regression"
        elif detected_problem_type:
            problem_type = detected_problem_type
        else:
            unique_values = len(y_train.unique())
            problem_type = "classification" if unique_values <= 20 or y_train.dtype == "object" else "regression"
        
        n_estimators = int(effective.get("n_estimators") or effective.get("iterations", "100"))
        max_depth_raw = effective.get("max_depth") or effective.get("depth")
        max_depth = int(max_depth_raw) if max_depth_raw not in (None, "") else 6
        learning_rate = float(effective.get("learning_rate", "0.1"))
        random_state = int(effective.get("random_state") or effective.get("random_seed", "42"))
        
        if problem_type == "classification":
            model = CatBoostClassifier(iterations=n_estimators, depth=max_depth, learning_rate=learning_rate, random_seed=random_state, verbose=False)
        else:
            model = CatBoostRegressor(iterations=n_estimators, depth=max_depth, learning_rate=learning_rate, random_seed=random_state, verbose=False)
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        model_payload = {
                    "estimator": model,
                    "X_test": X_test,
                    "y_true": y_test,
            "y_pred": predictions,
                    "problem_type": problem_type,
            "dataset_id": train_input.get("dataset_id") or (test_input.get("dataset_id") if isinstance(test_input, dict) else None),
            "dataset_name": train_input.get("dataset_name") or (test_input.get("dataset_name") if isinstance(test_input, dict) else None),
            "raw_schema": train_input.get("raw_schema"),
            "encoded_columns": train_input.get("encoded_columns") or [],
            "preprocessors": train_input.get("preprocessors", []),
                    "algorithm": "CatBoost",
        }
        self._record_property_updates_if_tuned(instance, effective, inputs)
        self._save_model_if_requested(instance, model_payload, "CatBoost")
        
        return NodeExecutionResult(
            outputs={
                "model": model_payload,
                "predictions": predictions,
            }
        )
    
    def _exec_shap_explainer(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute SHAP explainer node."""
        try:
            import shap  # type: ignore
        except ImportError:
            raise ValueError("SHAP Explainer requires shap package. Install with: pip install shap")
        
        model_input = inputs.get("model", {})
        df_input = inputs.get("dataframe", {})
        
        if not isinstance(model_input, dict) or "estimator" not in model_input:
            raise ValueError("SHAP Explainer requires a model input")
        if not isinstance(df_input, dict) or "data" not in df_input:
            raise ValueError("SHAP Explainer requires a dataframe input")
        
        model = model_input["estimator"]
        X = df_input["data"]
        explainer_type = instance.properties.get("explainer_type", "tree")
        sample_size = int(instance.properties.get("sample_size", "100"))
        
        # Sample data if too large
        if len(X) > sample_size:
            X_sample = X.sample(n=min(sample_size, len(X)), random_state=42)
        else:
            X_sample = X
        
        try:
            if explainer_type == "tree":
                explainer = shap.TreeExplainer(model)
            elif explainer_type == "kernel":
                explainer = shap.KernelExplainer(model.predict, X_sample)
            elif explainer_type == "linear":
                explainer = shap.LinearExplainer(model, X_sample)
            else:
                explainer = shap.TreeExplainer(model) if hasattr(model, 'tree_') or hasattr(model, 'estimators_') else shap.KernelExplainer(model.predict, X_sample)
            
            shap_values = explainer.shap_values(X_sample)
            
            # Handle multi-class case
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            
            # Phase 2: charts no-op; no graph output (will be reimplemented in Python later).
            return NodeExecutionResult(outputs={})
        except Exception as e:
            raise ValueError(f"SHAP explanation failed: {e}")
    
    def _exec_data_validator(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute data validator node."""
        df_input = inputs.get("dataframe", {})
        if not isinstance(df_input, dict) or "data" not in df_input:
            raise ValueError("Data Validator requires a dataframe input")
        
        df = df_input["data"].copy()
        checks = instance.properties.get("checks", "all").split(",")
        checks = [c.strip() for c in checks]
        
        if "all" in checks:
            checks = ["missing", "duplicates", "outliers", "dtypes", "ranges"]
        
        report = {}
        
        if "missing" in checks:
            missing_counts = df.isnull().sum()
            missing_pct = (missing_counts / len(df)) * 100
            report["missing_values"] = {
                "counts": missing_counts[missing_counts > 0].to_dict(),
                "percentages": missing_pct[missing_pct > 0].to_dict(),
            }
        
        if "duplicates" in checks:
            duplicate_count = df.duplicated().sum()
            report["duplicates"] = {
                "count": int(duplicate_count),
                "percentage": float((duplicate_count / len(df)) * 100) if len(df) > 0 else 0.0,
            }
        
        if "outliers" in checks:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            outliers = {}
            for col in numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                if outlier_count > 0:
                    outliers[col] = {
                        "count": int(outlier_count),
                        "percentage": float((outlier_count / len(df)) * 100),
                    }
            report["outliers"] = outliers
        
        if "dtypes" in checks:
            report["data_types"] = df.dtypes.astype(str).to_dict()
        
        if "ranges" in checks:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            ranges = {}
            for col in numeric_cols:
                ranges[col] = {
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                }
            report["ranges"] = ranges
        
        return NodeExecutionResult(
            outputs={
                "validation_report": report,
                "dataframe": df_input,
            }
        )

    def _create_base_model(self, model_type: str, problem_type: str, params: Dict[str, Any]) -> Any:
        """Helper method to create a base model instance."""
        model_type_lower = model_type.lower().replace(" ", "_").replace("-", "_")
        
        default_params = {
            "random_state": int(params.get("random_state", 42)),
        }
        default_params.update(params)
        
        if model_type_lower in ("random_forest", "rf"):
            if problem_type == "regression":
                from sklearn.ensemble import RandomForestRegressor
                return RandomForestRegressor(**{k: v for k, v in default_params.items() if k != "random_state"}, random_state=default_params["random_state"])
            return RandomForestClassifier(**{k: v for k, v in default_params.items() if k in ["n_estimators", "max_depth", "random_state"]})
        elif model_type_lower in ("svm", "support_vector_machine"):
            if problem_type == "regression":
                from sklearn.svm import SVR
                return SVR(**{k: v for k, v in default_params.items() if k in ["kernel", "C", "gamma"]})
            from sklearn.svm import SVC
            return SVC(**{k: v for k, v in default_params.items() if k in ["kernel", "C", "gamma", "random_state"]})
        elif model_type_lower in ("logistic_regression", "log_reg"):
            return LogisticRegression(**{k: v for k, v in default_params.items() if k in ["C", "max_iter", "random_state"]})
        elif model_type_lower in ("linear_regression", "lin_reg"):
            return LinearRegression(**{k: v for k, v in default_params.items() if k in ["fit_intercept"]})
        elif model_type_lower in ("gradient_boosting", "gb"):
            if problem_type == "regression":
                return GradientBoostingRegressor(**{k: v for k, v in default_params.items() if k in ["n_estimators", "learning_rate", "max_depth", "random_state"]})
            return GradientBoostingClassifier(**{k: v for k, v in default_params.items() if k in ["n_estimators", "learning_rate", "max_depth", "random_state"]})
        elif model_type_lower == "adaboost":
            return AdaBoostClassifier(**{k: v for k, v in default_params.items() if k in ["n_estimators", "learning_rate", "random_state"]})
        elif model_type_lower == "knn":
            if problem_type == "regression":
                return KNeighborsRegressor(**{k: v for k, v in default_params.items() if k in ["n_neighbors", "weights"]})
            return KNeighborsClassifier(**{k: v for k, v in default_params.items() if k in ["n_neighbors", "weights"]})
        elif model_type_lower in ("naive_bayes", "nb"):
            return GaussianNB(**{k: v for k, v in default_params.items() if k == "var_smoothing"})
        elif model_type_lower == "xgboost":
            try:
                import xgboost as xgb
            except ImportError:
                raise ValueError("Hyperparameter Tuner with XGBoost requires xgboost. Install with: pip install xgboost")
            if problem_type == "regression":
                return xgb.XGBRegressor(**{k: v for k, v in default_params.items() if k in ["n_estimators", "max_depth", "learning_rate", "random_state"]})
            return xgb.XGBClassifier(**{k: v for k, v in default_params.items() if k in ["n_estimators", "max_depth", "learning_rate", "random_state"]})
        elif model_type_lower == "lightgbm":
            try:
                import lightgbm as lgb
            except ImportError:
                raise ValueError("Hyperparameter Tuner with LightGBM requires lightgbm. Install with: pip install lightgbm")
            if problem_type == "regression":
                return lgb.LGBMRegressor(**{k: v for k, v in default_params.items() if k in ["n_estimators", "max_depth", "learning_rate", "random_state"]}, verbose=-1)
            return lgb.LGBMClassifier(**{k: v for k, v in default_params.items() if k in ["n_estimators", "max_depth", "learning_rate", "random_state"]}, verbose=-1)
        elif model_type_lower == "catboost":
            try:
                from catboost import CatBoostClassifier, CatBoostRegressor
            except ImportError:
                raise ValueError("Hyperparameter Tuner with CatBoost requires catboost. Install with: pip install catboost")
            if problem_type == "regression":
                return CatBoostRegressor(**{k: v for k, v in default_params.items() if k in ["iterations", "depth", "learning_rate", "random_seed"]}, verbose=False)
            return CatBoostClassifier(**{k: v for k, v in default_params.items() if k in ["iterations", "depth", "learning_rate", "random_seed"]}, verbose=False)
        else:
            # Default to Random Forest
            if problem_type == "regression":
                from sklearn.ensemble import RandomForestRegressor
                return RandomForestRegressor(random_state=42)
            return RandomForestClassifier(random_state=42)
