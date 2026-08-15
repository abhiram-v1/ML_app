from __future__ import annotations

import heapq
import json
import logging
import os
import sys
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Lazy sklearn loading — defers the ~1-2 s import cost until the first
# pipeline execution, so the UI appears immediately on startup.
# All executor methods reference these names directly; they are injected
# into this module's globals by _ensure_sklearn_loaded() on first use.
# ---------------------------------------------------------------------------
_SKLEARN_LOADED = False

def _ensure_sklearn_loaded() -> None:
    """Import sklearn into module globals on first call; no-op thereafter."""
    global _SKLEARN_LOADED
    if _SKLEARN_LOADED:
        return
    _SKLEARN_LOADED = True

    from sklearn.cluster import KMeans
    from sklearn.ensemble import (
        AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
        RandomForestClassifier, VotingClassifier, VotingRegressor,
        StackingClassifier, StackingRegressor,
    )
    from sklearn.linear_model import (
        LogisticRegression, LinearRegression, SGDRegressor, Ridge, Lasso, ElasticNet,
    )
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix, f1_score,
        mean_absolute_error, mean_squared_error, precision_score, r2_score,
        recall_score, silhouette_score, roc_curve, auc,
        precision_recall_curve, average_precision_score,
    )
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.model_selection import (
        train_test_split, GridSearchCV, RandomizedSearchCV,
        KFold, StratifiedKFold, cross_val_score,
    )
    from sklearn.preprocessing import (
        PolynomialFeatures, StandardScaler,
        OneHotEncoder, LabelEncoder, OrdinalEncoder,
        MinMaxScaler, RobustScaler, MaxAbsScaler,
    )
    from sklearn.feature_selection import (
        SelectKBest, f_classif, f_regression,
        mutual_info_classif, mutual_info_regression,
        RFE, SelectFromModel, VarianceThreshold,
    )
    # Inject all imported names into this module's globals so existing
    # executor code (which references them as bare names) continues to work.
    _g = globals()
    for _name, _val in locals().items():
        if not _name.startswith('_'):
            _g[_name] = _val

from .config_manager import get_global_config_manager
from .dataset_manager import DatasetManager
from .graph_manager import GraphManager
from .gpu_utils import is_cuml_available
from .cpu_utils import effective_n_jobs
from .nodes import Connection, NodeDefinition, NodeInstance, NodeRegistry, NodeStatus, PortDirection
from .variable_store import VariableStore
from .expression_evaluator import ExpressionEvaluator
from .data_profiler import DataProfiler, ProfilerFindings
from .model_store import ModelStore

# scipy is imported lazily at the few call sites that need it: importing
# scipy.signal/scipy.stats here costs ~0.8 s of app startup, and most
# sessions never run the smoothing/winsorize nodes that use them.
try:
    from importlib.util import find_spec as _find_spec
    SCIPY_AVAILABLE = _find_spec("scipy") is not None
except (ImportError, ValueError):
    SCIPY_AVAILABLE = False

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


from .execution_types import NodeExecutionResult  # shared with executor mixins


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
        """Create graph from dictionary with structural validation.

        Unknown node types are skipped with a warning.
        Connections whose endpoints reference missing nodes are pruned so that
        they cannot produce misleading cycle-detection errors later.
        Duplicate node IDs are deduplicated (last-write wins).
        """
        import logging
        _log = logging.getLogger(__name__)

        model = cls()
        seen_ids: set = set()

        # --- Nodes ---
        unknown_types: list = []
        for node_data in data.get("nodes", []):
            node_id = node_data.get("node_id")
            type_name = node_data.get("type_name", "")
            if not node_id:
                _log.warning("Skipping node with missing node_id (type=%s)", type_name)
                continue
            if node_id in seen_ids:
                _log.warning("Duplicate node_id '%s' — keeping last definition", node_id)
                # Remove the earlier instance before re-adding
                model.nodes.pop(node_id, None)
            seen_ids.add(node_id)
            definition = registry.get(type_name)
            if definition is None:
                unknown_types.append(type_name)
                _log.warning("Unknown node type '%s' (node_id=%s) — skipped", type_name, node_id)
                continue
            instance = NodeInstance(
                node_id=node_id,
                definition=definition,
                properties=node_data.get("properties", {}),
                position=tuple(node_data.get("position", (0, 0))),
            )
            model.add_node(instance)

        if unknown_types:
            unique_unknown = sorted(set(unknown_types))
            _log.warning(
                "Graph loaded with %d unresolvable node type(s): %s. "
                "Connected edges were pruned.",
                len(unique_unknown), unique_unknown,
            )

        # --- Connections (prune dangling endpoints) ---
        valid_ids = set(model.nodes.keys())
        pruned = 0
        for conn_data in data.get("connections", []):
            src, tgt = conn_data.get("source_node"), conn_data.get("target_node")
            if src not in valid_ids or tgt not in valid_ids:
                pruned += 1
                continue
            target_port = conn_data["target_port"]
            target_instance = model.nodes.get(tgt)
            if (
                target_instance is not None
                and target_instance.definition.type_name == "tune_model"
                and target_port == "parameter_ranges"
            ):
                target_port = "search_space"
            conn = Connection(
                source_node=src,
                source_port=conn_data["source_port"],
                target_node=tgt,
                target_port=target_port,
                joints=conn_data.get("joints", []),
            )
            model.add_connection(conn)
        if pruned:
            _log.warning("Pruned %d connection(s) referencing missing nodes.", pruned)

        # --- Comment boxes ---
        for comment_data in data.get("comment_boxes", []):
            model.add_comment_box(
                comment_id=comment_data["comment_id"],
                name=comment_data["name"],
                color=comment_data["color"],
                position=tuple(comment_data["position"]),
                node_ids=comment_data.get("node_ids", []),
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
    traceback_str: Optional[str] = None   # Full traceback for display in Errors tab
    failed_node_id: Optional[str] = None  # Node that caused the failure (if applicable)

# ---------------------------------------------------------------------------
# Mixin imports — executor method groups live in executors/ sub-package
# ---------------------------------------------------------------------------
from .executors.dataset_exec import DatasetExecMixin
from .executors.preprocessing_exec import PreprocessingExecMixin
from .executors.classic_ml_exec import ClassicMlExecMixin
from .executors.dl_exec import DlExecMixin
from .executors.advanced_ml_exec import AdvancedMlExecMixin
from .executors.visualization_exec import VisualizationExecMixin
from .executors.dataframe_ops_exec import DataframeOpsExecMixin
from .executors.control_flow_exec import ControlFlowExecMixin
from .executors.io_exec import IoExecMixin
from .executors.statistics_exec import StatisticsExecMixin



class PipelineExecutor(DatasetExecMixin, PreprocessingExecMixin, ClassicMlExecMixin, DlExecMixin, AdvancedMlExecMixin, VisualizationExecMixin, DataframeOpsExecMixin, ControlFlowExecMixin, IoExecMixin, StatisticsExecMixin):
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
        # In-memory channels used by Spawn / Use Spawn for one pipeline run.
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
        execs["manual_input"] = lambda inst, inputs, graph: self._exec_manual_input(inst, inputs)
        execs["data_input"] = lambda inst, inputs, graph: self._exec_data_input(inst, inputs)
        execs["saved_model_ref"] = lambda inst, inputs, graph: self._exec_saved_model_ref(inst, inputs)
        execs["predict"] = lambda inst, inputs, graph: self._exec_predict(inputs, inst)
        execs["prediction_results"] = lambda inst, inputs, graph: self._exec_prediction_results(inputs, inst, graph)
        execs["save_dataset"] = lambda inst, inputs, graph: self._exec_save_dataset(inputs, inst)
        execs["missing_values"] = lambda inst, inputs, graph: self._exec_cleaner(inputs, inst)
        execs["outlier_treatment"] = lambda inst, inputs, graph: self._exec_outlier_treatment(inputs, inst)
        execs["distribution_transform"] = lambda inst, inputs, graph: self._exec_distribution_transform(inputs, inst)
        execs["categorical_normalize"] = lambda inst, inputs, graph: self._exec_categorical_normalize(inputs, inst)
        execs["rare_category_consolidation"] = lambda inst, inputs, graph: self._exec_rare_category_consolidation(inputs, inst)
        execs["categorical_encoding"] = lambda inst, inputs, graph: self._exec_categorical_encoding(inputs, inst)
        execs["feature_scaling"] = lambda inst, inputs, graph: self._exec_feature_scaling(inputs, inst)
        execs["drop_columns"] = lambda inst, inputs, graph: self._exec_drop_columns(inst, inputs)
        execs["select_columns"] = lambda inst, inputs, graph: self._exec_select_columns(inst, inputs)
        execs["train_test_split"] = lambda inst, inputs, graph: self._exec_split(inst, inputs)

        execs["combine_datasets"] = lambda inst, inputs, graph: self._exec_combine_datasets(inst, inputs)
        execs["schema_converter"] = lambda inst, inputs, graph: self._exec_schema_converter(inst, inputs)
        execs["spawn"] = lambda inst, inputs, graph: self._exec_spawn(inst, inputs)
        execs["spawn_use"] = lambda inst, inputs, graph: self._exec_spawn_use(inst, inputs)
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

        # Model tuning / CV
        execs["model_setup"] = lambda inst, inputs, graph: self._exec_model_setup(inst, inputs)
        execs["parameter_ranges"] = lambda inst, inputs, graph: self._exec_parameter_ranges(inst, inputs)
        execs["validation_settings"] = lambda inst, inputs, graph: self._exec_validation_settings(inst, inputs)
        execs["tune_model"] = lambda inst, inputs, graph: self._exec_tune_model(inst, inputs)
        execs["tuning_results"] = lambda inst, inputs, graph: self._exec_tuning_results(inst, inputs)
        execs["cross_validation"] = lambda inst, inputs, graph: self._exec_cross_validation(inst, inputs)
        execs["stratified_cv"] = lambda inst, inputs, graph: self._exec_stratified_cv(inst, inputs)
        execs["ensemble"] = lambda inst, inputs, graph: self._exec_ensemble(inst, inputs)

        # Advanced / proposed nodes
        execs["feature_encoder"] = lambda inst, inputs, graph: self._exec_feature_encoder(inst, inputs)
        execs["feature_selector"] = lambda inst, inputs, graph: self._exec_feature_selector(inst, inputs)
        execs["cross_validator"] = lambda inst, inputs, graph: self._exec_cross_validator(inst, inputs)
        execs["xgboost"] = lambda inst, inputs, graph: self._exec_xgboost(inst, inputs)
        execs["lightgbm"] = lambda inst, inputs, graph: self._exec_lightgbm(inst, inputs)
        execs["catboost"] = lambda inst, inputs, graph: self._exec_catboost(inst, inputs)
        execs["shap_explainer"] = lambda inst, inputs, graph: self._exec_shap_explainer(inst, inputs)
        execs["feature_selection"] = lambda inst, inputs, graph: self._exec_feature_selection(inst, inputs)

        # Production / control-flow nodes
        execs["try_catch"] = lambda inst, inputs, graph: self._exec_try_catch(inst, inputs)
        execs["retry"] = lambda inst, inputs, graph: self._exec_retry(inst, inputs)
        execs["validate"] = lambda inst, inputs, graph: self._exec_validate(inst, inputs)
        execs["log"] = lambda inst, inputs, graph: self._exec_log(inst, inputs)
        execs["inspect"] = lambda inst, inputs, graph: self._exec_inspect(inst, inputs)
        execs["statistics"] = lambda inst, inputs, graph: self._exec_statistics(inst, inputs)
        execs["correlation_analysis"] = lambda inst, inputs, graph: self._exec_correlation_analysis(inst, inputs)
        execs["distribution_analysis"] = lambda inst, inputs, graph: self._exec_distribution_analysis(inst, inputs)
        execs["relationship_test"] = lambda inst, inputs, graph: self._exec_relationship_test(inst, inputs)
        execs["breakpoint"] = lambda inst, inputs, graph: self._exec_breakpoint(inst, inputs)
        execs["extract"] = lambda inst, inputs, graph: self._exec_extract(inst, inputs)
        self._executors = execs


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
        # Ensure sklearn is loaded before any executor can reference it
        _ensure_sklearn_loaded()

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
        
        skipped_nodes: set = set()
        # (node_id, port_name) pairs for outputs that were NOT produced — used to
        # propagate branch inactivity without skipping the branch node itself.
        inactive_ports: set = set()
        total_nodes = len(ordered_nodes)
        for i, node_id in enumerate(ordered_nodes):
            instance = graph.nodes[node_id]

            # Check if node is paused using proper state-driven property
            is_paused = instance.is_paused

            # Check if any input source was skipped or came from an inactive port
            input_skipped = False
            if not is_paused:
                for connection in graph.connections:
                    if connection.target_node == node_id:
                        src_key = (connection.source_node, connection.source_port)
                        if connection.source_node in skipped_nodes or src_key in inactive_ports:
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
                    instance.error_message = f"No executor registered for node type: {instance.definition.type_name}"
                    if node_finish_callback:
                        node_finish_callback(node_id, False)
                    return ExecutionOutcome(
                        False,
                        f"Unsupported node: {instance.definition.display_name}",
                        failed_node_id=node_id,
                    )
                
                # Store outputs in port_values FIRST (before checking pause)
                for port_name, value in result.outputs.items():
                    port_values[(node_id, port_name)] = value

                # Mark output ports that were NOT produced as inactive so
                # downstream-only nodes (e.g. the inactive branch arm) are skipped.
                produced = set(result.outputs.keys())
                for out_spec in instance.definition.outputs:
                    if out_spec.name not in produced:
                        inactive_ports.add((node_id, out_spec.name))
                
                # Check if breakpoint paused execution
                if instance.definition.type_name == "breakpoint" and self._paused:
                    # Store pause state (with outputs already in port_values).
                    # No copy needed — run() returns immediately after this, so
                    # port_values has no other references that could mutate it.
                    self._pause_state = {
                        "current_node_index": i,
                        "port_values": port_values,
                        "node_id": node_id
                    }
                    if status_callback:
                        status_callback(f"Pipeline paused at breakpoint: {instance.definition.display_name}")
                    if node_finish_callback:
                        node_finish_callback(node_id, True)  # Mark breakpoint as successful
                    # Return special outcome indicating pause
                    return ExecutionOutcome(False, "Pipeline paused at breakpoint")
                    
                # Store console output in node properties for UI display
                if instance.definition.type_name in (
                    "console", "log", "inspect", "statistics", "correlation_analysis",
                    "distribution_analysis", "relationship_test", "extract",
                ) and "console_output" in result.outputs:
                    instance.properties["_console_output"] = result.outputs["console_output"]
                    
                if node_finish_callback:
                    node_finish_callback(node_id, True)
                    
            except Exception as exc:
                exc_type = type(exc).__name__
                exc_msg  = str(exc).strip() or exc_type
                # Prefix with the exception class so the console shows
                # "AttributeError: ..." instead of just the bare message.
                instance.error_message = (
                    exc_msg if exc_msg.startswith(exc_type)
                    else f"{exc_type}: {exc_msg}"
                )
                if node_finish_callback:
                    node_finish_callback(node_id, False)
                return ExecutionOutcome(
                    False,
                    f"Error in node '{instance.definition.display_name}': {instance.error_message}",
                    failed_node_id=node_id,
                )

            model_types = {
                "random_forest", "linear_regression", "svm", "logistic_regression",
                "gradient_boosting", "adaboost", "knn",
                "naive_bayes", "kmeans", "xgboost"
            }
            
            # Check if this node is a model node (either standard or custom/SDK node).
            # Custom nodes are identified by a "sdk_" type_name prefix OR by the fact
            # that they produced a "model" output port — whichever applies first.
            is_model_node = instance.definition.type_name in model_types

            if not is_model_node:
                # Check if it's a custom SDK-prefixed node type
                if instance.definition.type_name.startswith("sdk_"):
                    # If the node produced a "model" output, treat it as a model node
                    if result is not None and "model" in result.outputs:
                        is_model_node = True
                # Any other unknown node that outputs a "model" port is also tracked
                elif result is not None and "model" in result.outputs:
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
                # Inference Results is a sink, so its prediction payload lives on
                # the connected input rather than on a node output port.
                pred_payload = self._collect_inputs(graph, port_values, node_id).get("predictions")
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
                    if instance and instance.definition.type_name == "combine_datasets":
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
        # Spawn links are intentionally wireless, so add their ordering edge
        # during scheduling while keeping the canvas uncluttered.
        virtual_edges: List[Tuple[str, str]] = []
        spawn_nodes = {nid for nid, node in graph.nodes.items() if node.definition.type_name == "spawn"}
        for target_id, node in graph.nodes.items():
            if node.definition.type_name != "spawn_use":
                continue
            channel = node.properties.get("spawn_channel", "").strip()
            source_id = next((nid for nid in spawn_nodes if channel and nid.startswith(channel)), None)
            if source_id:
                virtual_edges.append((source_id, target_id))

        incoming_count: Dict[str, int] = {node_id: 0 for node_id in graph.nodes}
        for connection in graph.connections:
            incoming_count[connection.target_node] = incoming_count.get(connection.target_node, 0) + 1
        for _source_id, target_id in virtual_edges:
            incoming_count[target_id] = incoming_count.get(target_id, 0) + 1

        ordered: List[str] = []

        # Priority: smaller value = processed first.
        def get_priority(nid: str) -> int:
            inst = graph.nodes.get(nid)
            if not inst:
                return 1
            if inst.definition.type_name == "spawn":
                return 0
            if inst.definition.type_name == "spawn_use":
                return 2
            return 1

        # Build outgoing-edge map once (O(E)) so the while loop is O(E) total
        # instead of O(N·E) from re-scanning graph.connections every iteration.
        adj: Dict[str, List[str]] = {}
        for conn in graph.connections:
            adj.setdefault(conn.source_node, []).append(conn.target_node)
        for source_id, target_id in virtual_edges:
            adj.setdefault(source_id, []).append(target_id)
        # Min-heap keyed by priority so we never sort inside the loop.
        ready_heap: List[Tuple[int, str]] = [
            (get_priority(nid), nid)
            for nid, count in incoming_count.items()
            if count == 0
        ]
        heapq.heapify(ready_heap)

        while ready_heap:
            _, node_id = heapq.heappop(ready_heap)
            ordered.append(node_id)
            for target_id in adj.get(node_id, []):
                incoming_count[target_id] -= 1
                if incoming_count[target_id] == 0:
                    heapq.heappush(ready_heap, (get_priority(target_id), target_id))

        if len(ordered) != len(graph.nodes):
            raise ValueError("Cycle detected in graph (or disconnected subgraphs cannot be resolved)")
        return ordered

    def _execute_node(self, instance: NodeInstance, inputs: Dict[str, Any], graph: GraphModel) -> NodeExecutionResult | None:
        # First check if it's an SDK node (Node SDK) or sdk_* type
        type_name = instance.definition.type_name


        # Fast-path dispatch via executor map
        executor = self._executors.get(type_name)
        if executor is not None:
            return executor(instance, inputs, graph)

        # Unknown node type
        return None

    # Node executors -----------------------------------------------------




    # Tabular-only in ML; DL tab gets tabular + mnist (and future image datasets) via builtin_dataset_dl
    _BUILTIN_DATASETS_TABULAR = ("iris", "wine", "breast_cancer", "digits")
    _BUILTIN_DATASETS_DL_EXTRA = ("mnist",)  # DL-only: MNIST (flattened); add mnist_images later for CNN


    # _infer_target removed as per user request for manual selection



    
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
            if isinstance(dtype, pd.CategoricalDtype) or dtype == object:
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
                if not SCIPY_AVAILABLE:
                    continue
                from scipy.stats import mstats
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
                        f"Target column must be explicitly selected in the '{node_name}' node properties. "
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
                        f"Target column must be explicitly selected in the '{node_name}' node properties. "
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
                if not SCIPY_AVAILABLE:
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
                from scipy.signal import savgol_filter
                return savgol_filter(data, window, polyorder)
            
            elif smoothing_method == "gaussian":
                if not SCIPY_AVAILABLE:
                    # Fallback to moving average if scipy not available
                    window = int(properties.get("smoothing_window", "5"))
                    window = max(3, min(window, len(data) // 2))
                    if window >= len(data):
                        return data
                    return np.convolve(data, np.ones(window) / window, mode='same')
                
                sigma = float(properties.get("smoothing_sigma", "1.0"))
                sigma = max(0.1, min(10.0, sigma))
                from scipy.ndimage import gaussian_filter1d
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













    # Variable operation methods --------------------------------------------------






    # Filter Rows method --------------------------------------------------


    # Branch method --------------------------------------------------


    # For Loop method --------------------------------------------------


    # Phase 2: Data Transformation Methods -----------------------------------------











    # Phase 3: Advanced ML Operations Methods -------------------------------------








    # Phase 5: Production Features - Error Handling
    
    
    
    
    # Phase 5: Production Features - Debugging & Monitoring
    
    
    
    
    
    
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
            lines.append(f">>> Input Columns: {n_features}")
        
        if feature_names and detail_level in ("standard", "verbose"):
            metadata["feature_names"] = list(feature_names)
            if len(feature_names) <= 10 or detail_level == "verbose":
                lines.append(f">>> Input Column Names:")
                for i, name in enumerate(feature_names[:20]):
                    lines.append(f"    {name}")
                if len(feature_names) > 20:
                    lines.append(f"    ... and {len(feature_names) - 20} more")
            else:
                lines.append(f">>> Input Column Names: {', '.join(feature_names[:5])}...")
        
        # Feature schema details (from saved model)
        feature_schema = data.get("feature_schema") or data.get("raw_schema", [])
        if feature_schema:
            metadata["feature_schema"] = feature_schema
        if feature_schema and detail_level == "verbose":
            lines.append(">>> Input Column Schema:")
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
                lines.append(">>> Column Importance (top 10):")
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
            f"[{timestamp}] Extract: Dimension Reduction Results",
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
                lines.append(f">>> Selected Columns: {n_selected}")
            
            # Get feature names
            feature_names = train_data.get("encoded_columns", [])
            if not feature_names and hasattr(X_train, 'columns'):
                feature_names = list(X_train.columns)
            
            if feature_names:
                metadata["selected_features"] = feature_names
                lines.append(">>> Column Names:")
                for i, name in enumerate(feature_names[:15]):
                    lines.append(f"    {i+1}. {name}")
                if len(feature_names) > 15:
                    lines.append(f"    ... and {len(feature_names) - 15} more")
        
        # Direct feature selection markers
        if "selected_features" in data:
            selected = data["selected_features"]
            metadata["selected_features"] = selected
            metadata["n_selected_features"] = len(selected)
            lines.append(f">>> Selected Columns: {len(selected)}")
            if detail_level in ("standard", "verbose"):
                for i, name in enumerate(selected[:15]):
                    lines.append(f"    {i+1}. {name}")
        
        # Feature scores if available
        if "feature_scores" in data:
            scores = data["feature_scores"]
            metadata["feature_scores"] = scores
            lines.append(">>> Column Scores:")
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
            
            lines.append(">>> Top Column Contributions:")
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
    


    # Phase 1: Professional ML Node Executions
    
    
    
    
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
    
    
    
    
    
    

    def _create_base_model(self, model_type: str, problem_type: str, params: Dict[str, Any]) -> Any:
        """Create a supported estimator and reject settings it cannot use."""
        model_type_lower = model_type.lower().replace(" ", "_").replace("-", "_")
        random_state = int(params.get("random_state", 42))

        if model_type_lower in ("random_forest", "rf"):
            if problem_type == "regression":
                from sklearn.ensemble import RandomForestRegressor
                estimator = RandomForestRegressor(random_state=random_state, n_jobs=effective_n_jobs())
            else:
                estimator = RandomForestClassifier(random_state=random_state, n_jobs=effective_n_jobs())
        elif model_type_lower in ("svm", "support_vector_machine"):
            if problem_type == "regression":
                from sklearn.svm import SVR
                estimator = SVR()
            else:
                from sklearn.svm import SVC
                estimator = SVC(random_state=random_state)
        elif model_type_lower in ("logistic_regression", "log_reg"):
            if problem_type != "classification":
                raise ValueError("Logistic Regression is only available for classification")
            estimator = LogisticRegression(random_state=random_state)
        elif model_type_lower in ("linear_regression", "lin_reg"):
            estimator = LinearRegression()
        elif model_type_lower in ("gradient_boosting", "gb"):
            if problem_type == "regression":
                estimator = GradientBoostingRegressor(random_state=random_state)
            else:
                estimator = GradientBoostingClassifier(random_state=random_state)
        elif model_type_lower == "adaboost":
            if problem_type == "regression":
                from sklearn.ensemble import AdaBoostRegressor
                estimator = AdaBoostRegressor(random_state=random_state)
            else:
                estimator = AdaBoostClassifier(random_state=random_state)
        elif model_type_lower == "knn":
            if problem_type == "regression":
                estimator = KNeighborsRegressor()
            else:
                estimator = KNeighborsClassifier()
        elif model_type_lower in ("naive_bayes", "nb"):
            if problem_type != "classification":
                raise ValueError("Naive Bayes is only available for classification")
            estimator = GaussianNB()
        elif model_type_lower == "xgboost":
            try:
                import xgboost as xgb
            except ImportError:
                raise ValueError("Model Tuning with XGBoost requires xgboost. Install with: pip install xgboost")
            if problem_type == "regression":
                estimator = xgb.XGBRegressor(random_state=random_state, n_jobs=effective_n_jobs(), verbosity=0)
            else:
                estimator = xgb.XGBClassifier(random_state=random_state, n_jobs=effective_n_jobs(), verbosity=0)
        elif model_type_lower == "lightgbm":
            try:
                import lightgbm as lgb
            except ImportError:
                raise ValueError("Model Tuning with LightGBM requires lightgbm. Install with: pip install lightgbm")
            if problem_type == "regression":
                estimator = lgb.LGBMRegressor(random_state=random_state, verbosity=-1, n_jobs=effective_n_jobs())
            else:
                estimator = lgb.LGBMClassifier(random_state=random_state, verbosity=-1, n_jobs=effective_n_jobs())
        elif model_type_lower == "catboost":
            try:
                from catboost import CatBoostClassifier, CatBoostRegressor
            except ImportError:
                raise ValueError("Model Tuning with CatBoost requires catboost. Install with: pip install catboost")
            if problem_type == "regression":
                estimator = CatBoostRegressor(random_seed=random_state, verbose=False)
            else:
                estimator = CatBoostClassifier(random_seed=random_state, verbose=False)
        else:
            raise ValueError(f"Unsupported model type '{model_type}'")

        supplied = dict(params)
        supplied.pop("random_state", None)
        valid = estimator.get_params(deep=True)
        unknown = sorted(set(supplied) - set(valid))
        if unknown:
            raise ValueError(
                f"{model_type.replace('_', ' ').title()} does not support: {', '.join(unknown)}"
            )
        if supplied:
            estimator.set_params(**supplied)
        return estimator
