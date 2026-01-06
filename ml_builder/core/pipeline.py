from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import json
import numpy as np
import pandas as pd
# Plotly imports removed - all visualizations now use C++ backend

from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, EditedNearestNeighbours, TomekLinks
from imblearn.combine import SMOTETomek, SMOTEENN
from sklearn.cluster import KMeans
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression, SGDRegressor, Ridge, Lasso, ElasticNet
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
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
from sklearn.svm import SVC, SVR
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

from .dataset_manager import DatasetManager
from .graph_manager import GraphManager
from .gpu_utils import is_cuml_available
from .nodes import Connection, NodeDefinition, NodeInstance, NodeRegistry, NodeStatus, PortDirection
from .variable_store import VariableStore
from .expression_evaluator import ExpressionEvaluator
from .data_profiler import DataProfiler, ProfilerFindings
from .model_store import ModelStore
from .node_sdk import is_sdk_node, execute_sdk_node, get_sdk_metadata

# Try to import C++ visualization bindings
try:
    from .cpp_viz_bindings import CppVizEngine, CPP_VIZ_AVAILABLE
    from ..ui.cpp_viz_widget import CppVizWidget
except ImportError:
    CPP_VIZ_AVAILABLE = False
    CppVizEngine = None
    CppVizWidget = None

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
        # Reset variable store for new pipeline execution
        self.variable_store.clear()
        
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
                
                # Check if breakpoint paused execution
                if instance.definition.type_name == "breakpoint" and self._paused:
                    # Store pause state
                    self._pause_state = {
                        "current_node_index": i,
                        "port_values": port_values.copy(),
                        "node_id": node_id
                    }
                    if status_callback:
                        status_callback(f"Pipeline paused at breakpoint: {instance.definition.display_name}")
                    # Return special outcome indicating pause
                    return ExecutionOutcome(False, "Pipeline paused at breakpoint")
                
                for port_name, value in result.outputs.items():
                    port_values[(node_id, port_name)] = value
                    
                # Store console output in node properties for UI display
                if instance.definition.type_name in ("console", "log", "inspect", "statistics") and "console_output" in result.outputs:
                    instance.properties["_console_output"] = result.outputs["console_output"]
                    
                if node_finish_callback:
                    node_finish_callback(node_id, True)
                    
            except Exception as exc:
                if node_finish_callback:
                    node_finish_callback(node_id, False)
                return ExecutionOutcome(False, f"Error in node '{instance.definition.display_name}': {str(exc)}")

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
            "scatter_plot", "roc_curve", "pr_curve", "confusion_matrix_plot",
            "feature_distribution", "correlation_heatmap", "model_comparison", "loss_curve"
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
        
        if isinstance(metrics, dict) or all_metrics:
            return ExecutionOutcome(True, "Training complete", metrics, all_metrics if all_metrics else None, artifacts or None)
        return ExecutionOutcome(True, "Pipeline executed", None, None, artifacts or None)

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
        
        # For metrics and model_comparison nodes, collect all model inputs as a list
        if instance and instance.definition.type_name in ("metrics", "model_comparison"):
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
            if test_data:
                inputs["test_data"] = test_data
        else:
            # Standard input collection for other nodes
            for connection in graph.connections:
                if connection.target_node != node_id:
                    continue
                key = (connection.source_node, connection.source_port)
                if key in port_values:
                    inputs[connection.target_port] = port_values[key]
        return inputs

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
        # First check if it's an SDK node
        if is_sdk_node(instance.definition):
            return self._exec_sdk_node(instance, inputs)
            
        type_name = instance.definition.type_name
        if type_name == "dataset":
            return self._exec_dataset(instance)
        if type_name == "test_dataset":
            return self._exec_test_dataset(instance)
        if type_name == "saved_model_ref":
            return self._exec_saved_model_ref(instance, inputs)
        if type_name == "predict":
            return self._exec_predict(inputs, instance)
        if type_name == "prediction_results":
            return self._exec_prediction_results(inputs, instance, graph)
        if type_name == "save_dataset":
            return self._exec_save_dataset(inputs, instance)
        if type_name == "data_cleaner":
            return self._exec_cleaner(inputs, instance)
        if type_name == "outlier_treatment":
            return self._exec_outlier_treatment(inputs, instance)
        if type_name == "distribution_transform":
            return self._exec_distribution_transform(inputs, instance)
        if type_name == "categorical_normalize":
            return self._exec_categorical_normalize(inputs, instance)
        if type_name == "rare_category_consolidation":
            return self._exec_rare_category_consolidation(inputs, instance)
        if type_name == "categorical_encoding":
            return self._exec_categorical_encoding(inputs, instance)
        if type_name == "feature_scaling":
            return self._exec_feature_scaling(inputs, instance)
        if type_name == "drop_columns":
            return self._exec_drop_columns(instance, inputs)
        if type_name == "select_columns":
            return self._exec_select_columns(instance, inputs)
        if type_name == "train_test_split":
            return self._exec_split(instance, inputs)
        if type_name == "data_split":
            return self._exec_data_split(instance, inputs)
        if type_name == "combine_models":
            return self._exec_combine_models(instance, inputs)
        if type_name == "standard_scaler":
            return self._exec_scaler(inputs)
        if type_name == "data_balancer":
            return self._exec_balancer(instance, inputs)
        if type_name == "data_profiler":
            return self._exec_data_profiler(instance, inputs)
        if type_name == "console":
            return self._exec_console(instance, inputs)
        if type_name == "random_forest":
            return self._exec_random_forest(instance, inputs)
        # Backward compatibility: redirect polynomial_regression to linear_regression
        if type_name == "polynomial_regression":
            # Set default degree to 2 if not set
            if "degree" not in instance.properties:
                instance.properties["degree"] = "2"
            return self._exec_linear_regression(instance, inputs)
        if type_name == "svm":
            return self._exec_svm(instance, inputs)
        if type_name == "logistic_regression":
            return self._exec_logistic_regression(instance, inputs)
        if type_name == "linear_regression":
            return self._exec_linear_regression(instance, inputs)
        if type_name == "gradient_boosting":
            return self._exec_gradient_boosting(instance, inputs)
        if type_name == "adaboost":
            return self._exec_adaboost(instance, inputs)
        if type_name == "knn":
            return self._exec_knn(instance, inputs)
        if type_name == "naive_bayes":
            return self._exec_naive_bayes(instance, inputs)
        if type_name == "kmeans":
            return self._exec_kmeans(instance, inputs)
        if type_name == "metrics":
            return self._exec_metrics(inputs, instance, graph)
        if type_name == "model_comparison":
            return self._exec_model_comparison(instance, inputs, graph)
        if type_name == "scatter_plot":
            return self._exec_scatter_plot(instance, inputs)
        if type_name == "roc_curve":
            return self._exec_roc_curve(instance, inputs)
        if type_name == "pr_curve":
            return self._exec_pr_curve(instance, inputs)
        if type_name == "confusion_matrix_plot":
            return self._exec_confusion_matrix_plot(instance, inputs)
        if type_name == "feature_distribution":
            return self._exec_feature_distribution(instance, inputs)
        if type_name == "correlation_heatmap":
            return self._exec_correlation_heatmap(instance, inputs)
        if type_name == "loss_curve":
            return self._exec_loss_curve(instance, inputs)
        if type_name == "get_variable":
            return self._exec_get_variable(instance, inputs)
        if type_name == "set_variable":
            return self._exec_set_variable(instance, inputs)
        if type_name == "increment_variable":
            return self._exec_increment_variable(instance, inputs)
        if type_name == "expression":
            return self._exec_expression(instance, inputs)
        if type_name == "python_code":
            return self._exec_python_code(instance, inputs)
        if type_name == "filter_rows":
            return self._exec_filter_rows(instance, inputs)
        if type_name == "branch":
            return self._exec_branch(instance, inputs)
        if type_name == "for_loop":
            return self._exec_for_loop(instance, inputs)
        if type_name == "select_columns":
            return self._exec_select_columns(instance, inputs)
        if type_name == "drop_columns":
            return self._exec_drop_columns(instance, inputs)
        if type_name == "group_by":
            return self._exec_group_by(instance, inputs)
        if type_name == "aggregate":
            return self._exec_aggregate(instance, inputs)
        if type_name == "create_column":
            return self._exec_create_column(instance, inputs)
        if type_name == "rename_columns":
            return self._exec_rename_columns(instance, inputs)
        if type_name == "sort":
            return self._exec_sort(instance, inputs)
        if type_name == "join_merge":
            return self._exec_join_merge(instance, inputs)
        if type_name == "pivot":
            return self._exec_pivot(instance, inputs)
        if type_name == "grid_search":
            return self._exec_grid_search(instance, inputs)
        if type_name == "random_search":
            return self._exec_random_search(instance, inputs)
        if type_name == "cross_validation":
            return self._exec_cross_validation(instance, inputs)
        if type_name == "stratified_cv":
            return self._exec_stratified_cv(instance, inputs)
        if type_name == "ensemble":
            return self._exec_ensemble(instance, inputs)
            

        if type_name == "feature_encoder":
            return self._exec_feature_encoder(instance, inputs)
        if type_name == "feature_selector":
            return self._exec_feature_selector(instance, inputs)
        if type_name == "hyperparameter_tuner":
            return self._exec_hyperparameter_tuner(instance, inputs)
        if type_name == "cross_validator":
            return self._exec_cross_validator(instance, inputs)
        if type_name == "xgboost":
            return self._exec_xgboost(instance, inputs)
        if type_name == "lightgbm":
            return self._exec_lightgbm(instance, inputs)
        if type_name == "catboost":
            return self._exec_catboost(instance, inputs)
        if type_name == "shap_explainer":
            return self._exec_shap_explainer(instance, inputs)
        if type_name == "data_validator":
            return self._exec_data_validator(instance, inputs)
        if type_name == "feature_selection":
            return self._exec_feature_selection(instance, inputs)
        # Phase 5: Production Features
        if type_name == "try_catch":
            return self._exec_try_catch(instance, inputs)
        if type_name == "retry":
            return self._exec_retry(instance, inputs)
        if type_name == "validate":
            return self._exec_validate(instance, inputs)
        if type_name == "log":
            return self._exec_log(instance, inputs)
        if type_name == "inspect":
            return self._exec_inspect(instance, inputs)
        if type_name == "statistics":
            return self._exec_statistics(instance, inputs)
        if type_name == "breakpoint":
            return self._exec_breakpoint(instance, inputs)
        if type_name == "file_io":
            return self._exec_file_io(instance, inputs)
        if type_name == "database":
            return self._exec_database(instance, inputs)
        if type_name == "api_call":
            return self._exec_api_call(instance, inputs)
        
        # Check for SDK nodes (custom nodes defined via Node SDK)
        if type_name.startswith("sdk_"):
            return self._exec_sdk_node(instance, inputs)
        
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
        
        # No auto-inference of target
        target_column = instance.properties.get("target_column") or ref.target_column
        
        # If target is present, drop it from feature frame for schema
        if target_column and target_column in ref.dataframe.columns:
            feature_frame = ref.dataframe.drop(columns=[target_column], errors="ignore").copy()
        else:
            feature_frame = ref.dataframe.copy()
            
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
                    "data": ref.dataframe.copy(),
                    "target": target_column,
                    "problem_type": ref.problem_type,
                    "dataset_id": dataset_id,
                    "dataset_name": ref.name,
                    "raw_schema": raw_schema,
                    "preprocessors": [],
                }
            }
        )

    # _infer_target removed as per user request for manual selection

    def _exec_cleaner(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Data Cleaner requires dataframe input")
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
            # === MODEL OUTPUT ===
            # Check for estimator OR algorithm/problem_type which implies a model results dict
            if "estimator" in data_input or ("algorithm" in data_input and "problem_type" in data_input):
                algorithm = data_input.get("algorithm", "Unknown Model")
                problem_type = data_input.get("problem_type", "unknown")
                dataset_name = data_input.get("dataset_name", "Unknown")
                
                lines.append(f"[{timestamp}] Model: {algorithm}")
                lines.append(f"         Type: {problem_type}")
                lines.append(f"         Dataset: {dataset_name}")
                
                y_true = data_input.get("y_true")
                y_pred = data_input.get("y_pred")
                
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
                        if encoded_columns and len(encoded_columns) == len(importances):
                            lines.append("")
                            lines.append(">>> feature_importances (top 5):")
                            sorted_idx = np.argsort(importances)[::-1][:5]
                            for idx in sorted_idx:
                                lines.append(f"    {encoded_columns[idx]}: {importances[idx]:.4f}")
                    except Exception:
                        pass
            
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
                if preprocessors:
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
                lines.append(f"[{timestamp}] Object: dict")
                for key, value in list(data_input.items())[:10]:
                    if key.startswith("_"):
                        continue
                    val_str = str(value)
                    if len(val_str) > 60:
                        val_str = val_str[:57] + "..."
                    lines.append(f">>> {key} = {val_str}")
        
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

    def _exec_outlier_treatment(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Outlier Treatment node - handles extreme values in numerical features."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Outlier Treatment requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        strategy = (instance.properties.get("strategy") or "iqr").lower()
        columns_str = instance.properties.get("columns", "").strip()
        
        # Get numeric columns to process
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)  # Exclude target column
        
        # If specific columns specified, filter to those
        if columns_str:
            specified_cols = [col.strip() for col in columns_str.split(",") if col.strip()]
            numeric_cols = [col for col in numeric_cols if col in specified_cols]
        
        if not numeric_cols:
            # No numeric columns to process, return unchanged
            return NodeExecutionResult(outputs={"dataframe": payload})
        
        df_processed = df.copy()
        
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 3:  # Need at least 3 values for outlier detection
                continue
            
            if strategy == "percentile":
                lower_pct = float(instance.properties.get("lower_percentile", "1.0"))
                upper_pct = float(instance.properties.get("upper_percentile", "99.0"))
                lower_bound = np.percentile(values, lower_pct)
                upper_bound = np.percentile(values, upper_pct)
                df_processed[col] = df_processed[col].clip(lower=lower_bound, upper=upper_bound)
            
            elif strategy == "iqr":
                Q1 = values.quantile(0.25)
                Q3 = values.quantile(0.75)
                IQR = Q3 - Q1
                multiplier = float(instance.properties.get("iqr_multiplier", "1.5"))
                lower_bound = Q1 - multiplier * IQR
                upper_bound = Q3 + multiplier * IQR
                df_processed[col] = df_processed[col].clip(lower=lower_bound, upper=upper_bound)
            
            elif strategy == "zscore":
                threshold = float(instance.properties.get("zscore_threshold", "3.0"))
                mean_val = values.mean()
                std_val = values.std()
                if std_val > 0:
                    z_scores = np.abs((df_processed[col] - mean_val) / std_val)
                    df_processed.loc[z_scores > threshold, col] = np.clip(
                        df_processed.loc[z_scores > threshold, col],
                        mean_val - threshold * std_val,
                        mean_val + threshold * std_val
                    )
            
            elif strategy == "winsorize":
                if not SCIPY_AVAILABLE or mstats is None:
                    raise ValueError("Winsorization requires scipy. Install with: pip install scipy")
                limits = float(instance.properties.get("winsorize_limit", "0.05"))
                df_processed[col] = mstats.winsorize(df_processed[col], limits=[limits, limits])
        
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

    def _exec_distribution_transform(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Distribution Transformation node - corrects skewed numerical feature distributions."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Distribution Transformation requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        transform_type = (instance.properties.get("transform_type") or "log").lower()
        columns_str = instance.properties.get("columns", "").strip()
        
        # Get numeric columns to process
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)  # Exclude target column
        
        # If specific columns specified, filter to those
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
                    "target": payload["target"],
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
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
        """Execute Rare Category Consolidation node - consolidates low-frequency categories."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Rare Category Consolidation requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        columns_str = instance.properties.get("columns", "").strip()
        threshold_type = (instance.properties.get("threshold_type") or "count").lower()
        threshold_value = instance.properties.get("threshold_value", "5")
        fallback_label = instance.properties.get("fallback_label", "Other")
        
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
                # Replace rare categories with fallback label
                df_processed[col] = df_processed[col].replace(rare_categories, fallback_label)
        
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

    def _exec_categorical_encoding(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Categorical Feature Encoding node - converts categorical to numerical."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Categorical Feature Encoding requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        encoding_method = (instance.properties.get("encoding_method") or "one_hot").lower()
        columns_str = instance.properties.get("columns", "").strip()
        handle_unknown = instance.properties.get("handle_unknown", "error")
        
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
        
        if encoding_method == "one_hot":
            encoder = OneHotEncoder(sparse_output=False, handle_unknown=handle_unknown, drop='first')
            encoded = encoder.fit_transform(df_processed[categorical_cols])
            encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))
            df_processed = df_processed.drop(columns=categorical_cols)
            df_processed = pd.concat([df_processed, encoded_df], axis=1)
        
        elif encoding_method == "ordinal":
            encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            df_processed[categorical_cols] = encoder.fit_transform(df_processed[categorical_cols])
        
        elif encoding_method == "frequency":
            # Frequency encoding - replace categories with their frequency
            for col in categorical_cols:
                freq_map = df_processed[col].value_counts().to_dict()
                df_processed[col] = df_processed[col].map(freq_map)
                df_processed[col] = df_processed[col].fillna(0)  # Handle unseen values
        
        elif encoding_method == "hashing":
            # Feature hashing
            n_features = int(instance.properties.get("hash_features", "10"))
            for col in categorical_cols:
                # Simple hash-based encoding
                df_processed[col] = df_processed[col].astype(str).apply(
                    lambda x: hash(x) % n_features
                )
        
        elif encoding_method == "target":
            # Target encoding (with leakage prevention)
            if not target_col:
                raise ValueError("Target encoding requires a target column to be set")
            
            # Calculate mean target per category (only on training data)
            # Note: In a real pipeline, this should use cross-validation or separate fit/transform
            # For simplicity, we use the full dataset but warn about potential leakage
            target_means = {}
            for col in categorical_cols:
                target_means[col] = df_processed.groupby(col)[target_col].mean().to_dict()
                df_processed[col] = df_processed[col].map(target_means[col])
                df_processed[col] = df_processed[col].fillna(df_processed[target_col].mean())
        
        else:
            raise ValueError(f"Unknown encoding method: {encoding_method}")
        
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

    def _exec_feature_scaling(self, inputs: Dict[str, Any], instance: NodeInstance) -> NodeExecutionResult:
        """Execute Feature Scaling and Normalization node - normalizes feature magnitudes."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Feature Scaling and Normalization requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        scaling_method = (instance.properties.get("scaling_method") or "standard").lower()
        columns_str = instance.properties.get("columns", "").strip()
        
        # Get numeric columns to process
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target_col = payload.get("target")
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)  # Exclude target column
        
        # Exclude binary columns (0/1) if specified
        exclude_binary = instance.properties.get("exclude_binary", "true").lower() == "true"
        if exclude_binary:
            binary_cols = [col for col in numeric_cols if df[col].nunique() == 2 and set(df[col].dropna().unique()).issubset({0, 1})]
            numeric_cols = [col for col in numeric_cols if col not in binary_cols]
        
        # If specific columns specified, filter to those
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
                    "target": payload["target"],
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_saved_model_ref(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Saved Model node - loads model and makes predictions on input dataframe."""
        if self.model_store is None:
            raise ValueError("Model store not available")
        
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Saved Model requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        if df.empty:
            raise ValueError("Saved Model requires non-empty dataframe input")
        
        model_id = instance.properties.get("model_id")
        if not model_id:
            raise ValueError("Saved Model node missing model reference")
        
        # Load model metadata and bundle
        meta = self.model_store.load_metadata(model_id)
        bundle = self.model_store.load_model_bundle(model_id)
        
        # Get target column name - try to get from dataset, otherwise use default
        target_column = "predictions"  # Default name
        if meta.dataset_id:
            dataset_ref = self.datasets.get_dataset(meta.dataset_id)
            if dataset_ref and dataset_ref.target_column:
                target_column = dataset_ref.target_column
        
        # Check if target column already exists in input dataframe with values
        if target_column in df.columns:
            # Check if the column has any non-null values
            if df[target_column].notna().any():
                raise ValueError(
                    f"Input dataset already contains the target column '{target_column}' with values. "
                    f"Did you mean to create predictions in a new column instead? "
                    f"Consider dropping the '{target_column}' column from your input dataset or using a different column name for predictions."
                )
        
        # Prepare data for prediction - similar to inference.py but adapted for pipeline
        encoded_columns = bundle.get("encoded_columns", [])
        
        # One-hot encode categorical columns
        encoded = pd.get_dummies(df, drop_first=True)
        encoded = encoded.reindex(columns=encoded_columns, fill_value=0)
        data = encoded
        
        # Apply preprocessors
        for step in bundle.get("preprocessors", []):
            processor = step.get("object")
            if processor is None:
                continue
            transformed = processor.transform(data.values if isinstance(data, pd.DataFrame) else data)
            if isinstance(data, pd.DataFrame) and hasattr(transformed, "shape"):
                if transformed.ndim == 2:
                    data = pd.DataFrame(transformed, columns=data.columns)
                else:
                    data = transformed
            else:
                data = transformed
        
        # Make predictions
        estimator = bundle["estimator"]
        predictions = estimator.predict(data)
        
        # Add predictions as a column to the dataframe
        df_result = df.copy()
        df_result[target_column] = predictions
        
        # Return dataframe in the expected format
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": df_result,
                    "target": target_column,
                    "problem_type": meta.problem_type,
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )
    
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
            # MERGE MODE: Collect all inputs into a list and output as single "output"
            effective_inputs = instance.get_effective_inputs()
            collected_data = []
            
            for input_spec in effective_inputs:
                if input_spec.direction == PortDirection.INPUT:
                    data = inputs.get(input_spec.name)
                    if data is not None:
                        collected_data.append(data)
            
            if not collected_data:
                raise ValueError("Data Merge requires at least one connected input")
            
            # If only one input, just pass it through
            if len(collected_data) == 1:
                merged_output = collected_data[0]
            else:
                # Multiple inputs - pack them into a list
                merged_output = collected_data
            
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

    def _exec_combine_models(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Combine Models node: takes multiple model inputs and combines them into a list."""
        # Collect all model inputs
        models = []
        effective_inputs = instance.get_effective_inputs()
        
        # Get models from dynamic input ports
        for input_spec in effective_inputs:
            if input_spec.direction == PortDirection.INPUT and input_spec.name.startswith("model_"):
                model_value = inputs.get(input_spec.name)
                if model_value is not None:
                    models.append(model_value)
        
        # Fallback: try to get any model inputs
        if not models:
            for key, value in inputs.items():
                if key.startswith("model_") or (isinstance(value, dict) and "estimator" in value):
                    models.append(value)
        
        if not models:
            raise ValueError("Combine Models requires at least one model input")
        
        # Return combined models as a list
        return NodeExecutionResult(
            outputs={
                "models": models
            }
        )

    def _exec_scaler(self, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Standard Scaler requires train/test inputs")

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_payload["X"])
        X_test = scaler.transform(test_payload["X"])
        encoded_columns = train_payload.get("encoded_columns")
        if encoded_columns is not None:
            X_train = pd.DataFrame(X_train, columns=encoded_columns)
            X_test = pd.DataFrame(X_test, columns=encoded_columns)
        preprocessors = list(train_payload.get("preprocessors", []))
        preprocessors.append({"type": "standard_scaler", "object": scaler})
        return NodeExecutionResult(
            outputs={
                "train": {
                    "X": X_train,
                    "y": train_payload["y"],
                    "problem_type": train_payload.get("problem_type"),
                    "dataset_id": train_payload.get("dataset_id"),
                    "dataset_name": train_payload.get("dataset_name"),
                    "raw_schema": train_payload.get("raw_schema"),
                    "encoded_columns": train_payload.get("encoded_columns"),
                    "preprocessors": preprocessors,
                },
                "test": {
                    "X": X_test,
                    "y": test_payload["y"],
                    "problem_type": test_payload.get("problem_type"),
                    "dataset_id": test_payload.get("dataset_id"),
                    "dataset_name": test_payload.get("dataset_name"),
                    "raw_schema": test_payload.get("raw_schema"),
                    "encoded_columns": test_payload.get("encoded_columns"),
                    "preprocessors": preprocessors,
                },
            }
        )

    def _exec_balancer(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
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
            if X is None or y is None:
                raise ValueError(f"{method.upper()} requires both features and labels")
            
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
        return NodeExecutionResult(outputs=outputs)

    def _prepare_model_data(self, instance: NodeInstance, payload: Dict[str, Any], target_col: Optional[str] = None, is_test: bool = False) -> tuple[pd.DataFrame, pd.Series | None, str | None, str | None]:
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
        if target_col and target_col in df_or_X.columns:
            y = df_or_X[target_col]
            X = df_or_X.drop(columns=[target_col])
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

    def _exec_random_forest(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Random Forest requires train/test data")

        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        # If problem type not set in payload or instance, default to classification
        if not problem_type:
             problem_type = "classification"

        n_estimators = int(instance.properties.get("n_estimators", 200))
        max_depth = instance.properties.get("max_depth")
        random_state = int(instance.properties.get("random_state", 42))
        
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
        self._save_model_if_requested(instance, model_payload, "RandomForest")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_svm(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("SVM requires train/test data")
        
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        if not problem_type:
             problem_type = "classification"

        kernel = instance.properties.get("kernel", "rbf")
        c = float(instance.properties.get("c", "1.0"))
        gamma_str = instance.properties.get("gamma", "scale")
        gamma = gamma_str if gamma_str in ("scale", "auto") else float(gamma_str)
        random_state = int(instance.properties.get("random_state", 42))
        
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
        self._save_model_if_requested(instance, model_payload, "SVM")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_logistic_regression(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Logistic Regression requires train/test data")
        
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        c = float(instance.properties.get("c", "1.0"))
        max_iter = int(instance.properties.get("max_iter", "1000"))
        random_state = int(instance.properties.get("random_state", 42))
        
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
        self._save_model_if_requested(instance, model_payload, "LogisticRegression")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_linear_regression(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Linear Regression requires train/test data")
        
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        # Get parameters
        degree = int(instance.properties.get("degree", "1") or "1")
        solver = instance.properties.get("solver", "normal").lower()
        loss = instance.properties.get("loss", "squared_error").lower()
        regularization = instance.properties.get("regularization", "none").lower()
        alpha = float(instance.properties.get("alpha", "1.0") or "1.0")
        l1_ratio = float(instance.properties.get("l1_ratio", "0.5") or "0.5")  # For elasticnet
        fit_intercept = instance.properties.get("fit_intercept", "true").lower() == "true"
        max_iter = int(instance.properties.get("max_iter", "1000") or "1000")
        learning_rate = instance.properties.get("learning_rate", "constant").lower()
        learning_rate_init = float(instance.properties.get("learning_rate_init", "0.01") or "0.01")
        random_state = int(instance.properties.get("random_state", "42") or "42")
        tol = float(instance.properties.get("tolerance", "1e-3") or "1e-3")
        include_bias = instance.properties.get("include_bias", "true").lower() == "true"
        interaction_only = instance.properties.get("interaction_only", "false").lower() == "true"
        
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
        self._save_model_if_requested(instance, model_payload, algorithm_name)
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_gradient_boosting(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Gradient Boosting requires train/test data")
        
        # Handle target selection and encoding if needed
        X_train, y_train, problem_type, target_col = self._prepare_model_data(instance, train_payload)
        X_test, y_test, _, _ = self._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)
        
        if not problem_type:
             problem_type = "classification"

        n_estimators = int(instance.properties.get("n_estimators", "100"))
        learning_rate = float(instance.properties.get("learning_rate", "0.1"))
        max_depth = int(instance.properties.get("max_depth", "3"))
        random_state = int(instance.properties.get("random_state", 42))
        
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
        self._save_model_if_requested(instance, model_payload, "GradientBoosting")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_adaboost(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("AdaBoost requires train/test data")
        
        n_estimators = int(instance.properties.get("n_estimators", "50"))
        learning_rate = float(instance.properties.get("learning_rate", "1.0"))
        random_state = int(instance.properties.get("random_state", 42))
        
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
        self._save_model_if_requested(instance, model_payload, "AdaBoost")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_knn(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("KNN requires train/test data")
        
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        n_neighbors = int(instance.properties.get("n_neighbors", "5"))
        weights = instance.properties.get("weights", "uniform")
        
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
        self._save_model_if_requested(instance, model_payload, "KNN")
        return NodeExecutionResult(outputs={"model": model_payload})

    def _exec_naive_bayes(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Naive Bayes requires train/test data")
        
        alpha = float(instance.properties.get("alpha", "1.0"))
        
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
        self._save_model_if_requested(instance, model_payload, "NaiveBayes")
        return NodeExecutionResult(outputs={"model": model_payload})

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

    def _exec_scatter_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        df = inputs["dataframe"]["data"]
        x_col = instance.properties.get("x_column")
        y_col = instance.properties.get("y_column")
        z_col = instance.properties.get("z_column")
        color_col = instance.properties.get("color_by")
        dimension = instance.properties.get("dimension", "2d")
        
        if not x_col or not y_col:
            return NodeExecutionResult(outputs={})
            
        if x_col not in df.columns or y_col not in df.columns:
            raise ValueError(f"Columns {x_col}, {y_col} not found in dataset")
        
        # Prepare data
        x_data = df[x_col].values
        y_data = df[y_col].values
        z_data = df[z_col].values if dimension == "3d" and z_col and z_col in df.columns else None
        color_data = df[color_col].values if color_col and color_col in df.columns else None
        
        # Apply smoothing if enabled (sort by x first for proper smoothing)
        if instance.properties.get("smoothing_enabled", "false").lower() == "true":
            # Sort by x for proper smoothing
            sort_indices = np.argsort(x_data)
            x_sorted = x_data[sort_indices]
            y_sorted = y_data[sort_indices]
            
            # Apply smoothing to y data
            y_smoothed = self._apply_smoothing(y_sorted, instance.properties)
            
            # Restore original order if needed (for scatter plots, we can keep sorted)
            x_data = x_sorted
            y_data = y_smoothed
            
            # Also smooth z_data if 3D
            if z_data is not None:
                z_sorted = z_data[sort_indices]
                z_smoothed = self._apply_smoothing(z_sorted, instance.properties)
                z_data = z_smoothed
        
        # Store data for lazy widget creation (must be created in main thread)
        is_3d = (dimension == "3d" and z_data is not None)
        title = instance.properties.get("title", f"{x_col} vs {y_col}" + (f" vs {z_col}" if is_3d else ""))
        
        widget_data = {
            "type": "scatter_plot",
            "x": x_data,
            "y": y_data,
            "z": z_data,
            "colors": color_data,
            "is_3d": is_3d,
            "title": title,
            "properties": dict(instance.properties)  # Pass all visualization properties
        }
        
        graph_id = self.graph_manager.add_widget_data(
            widget_data,
            instance.node_id,
            title,
            "scatter_plot",
            features_used=[x_col, y_col] + ([z_col] if z_col else [])
        )
        
        return NodeExecutionResult(outputs={"graph_output": graph_id})

    def _exec_roc_curve(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        model_payload = inputs["model"]
        estimator = model_payload["estimator"]
        X_test = model_payload["X_test"]
        y_test = model_payload["y_true"]
        
        if not hasattr(estimator, "predict_proba"):
            raise ValueError("Model does not support probability prediction required for ROC curve")
            
        y_score = estimator.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        
        # Apply smoothing if enabled
        if instance.properties.get("smoothing_enabled", "false").lower() == "true":
            # Smooth TPR (True Positive Rate) - FPR is already sorted
            tpr = self._apply_smoothing(np.array(tpr), instance.properties)
            # Recalculate AUC with smoothed curve
            roc_auc = auc(fpr, tpr)
        
        # Store data for lazy widget creation
        title = instance.properties.get("title", "ROC Curve")
        
        widget_data = {
            "type": "roc_curve",
            "fpr": np.array(fpr),
            "tpr": np.array(tpr),
            "auc": roc_auc,
            "title": title,
            "properties": dict(instance.properties)  # Pass all visualization properties
        }
        
        graph_id = self.graph_manager.add_widget_data(
            widget_data,
            instance.node_id,
            title,
            "roc_curve",
            model_name=model_payload.get("algorithm", "Model")
        )
        
        return NodeExecutionResult(outputs={"graph_output": graph_id})

    def _exec_pr_curve(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        model_payload = inputs["model"]
        estimator = model_payload["estimator"]
        X_test = model_payload["X_test"]
        y_test = model_payload["y_true"]
        
        if not hasattr(estimator, "predict_proba"):
            raise ValueError("Model does not support probability prediction required for PR curve")
            
        y_score = estimator.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_score)
        ap = average_precision_score(y_test, y_score)
        
        # Apply smoothing if enabled
        if instance.properties.get("smoothing_enabled", "false").lower() == "true":
            # Smooth precision - recall is already sorted
            precision = self._apply_smoothing(np.array(precision), instance.properties)
            # Recalculate AP with smoothed curve
            ap = average_precision_score(y_test, y_score)
        
        # Store data for lazy widget creation
        title = instance.properties.get("title", "Precision-Recall Curve")
        
        widget_data = {
            "type": "pr_curve",
            "precision": np.array(precision),
            "recall": np.array(recall),
            "ap": ap,
            "title": title,
            "properties": dict(instance.properties)  # Pass all visualization properties
        }
        
        graph_id = self.graph_manager.add_widget_data(
            widget_data,
            instance.node_id,
            title,
            "pr_curve",
            model_name=model_payload.get("algorithm", "Model")
        )
        
        return NodeExecutionResult(outputs={"graph_output": graph_id})

    def _exec_confusion_matrix_plot(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        model_payload = inputs["model"]
        estimator = model_payload["estimator"]
        X_test = model_payload["X_test"]
        y_test = model_payload["y_true"]
        
        y_pred = estimator.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Get unique labels for row/column headers
        labels = sorted(set(list(y_test) + list(y_pred)))
        labels_str = [str(l) for l in labels]
        
        # Store data for lazy widget creation
        title = instance.properties.get("title", "Confusion Matrix")
        
        widget_data = {
            "type": "confusion_matrix",
            "matrix": cm.astype(np.int32),
            "labels": labels_str,
            "title": title,
            "properties": dict(instance.properties)  # Pass all visualization properties
        }
        
        graph_id = self.graph_manager.add_widget_data(
            widget_data,
            instance.node_id,
            title,
            "confusion_matrix",
            model_name=model_payload.get("algorithm", "Model")
        )
        
        return NodeExecutionResult(outputs={"graph_output": graph_id})

    def _exec_feature_distribution(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        payload = inputs["dataframe"]
        df = payload["data"]
        features_json = instance.properties.get("features", "[]")
        try:
            features = json.loads(features_json)
        except json.JSONDecodeError:
            features = []
            
        if not features:
            # Default to first numeric column
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                features = [numeric_cols[0]]
            else:
                return NodeExecutionResult(outputs={})
            
        if not features:
            return NodeExecutionResult(outputs={})
        
        # For now, handle single feature (histogram only in C++)
        # TODO: Support multiple features and box/violin plots
        col = features[0]
        bins = int(instance.properties.get("bins", "30"))
        
        data = df[col].dropna().values
        
        # Store data for lazy widget creation
        title = instance.properties.get("title", f"Distribution of {col}")
        
        widget_data = {
            "type": "feature_distribution",
            "data": data,
            "bins": bins,
            "title": title,
            "properties": dict(instance.properties)  # Pass all visualization properties
        }
        
        graph_id = self.graph_manager.add_widget_data(
            widget_data,
            instance.node_id,
            title,
            "feature_distribution",
            features_used=features
        )
        
        return NodeExecutionResult(outputs={"graph_output": graph_id})

    def _exec_correlation_heatmap(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        payload = inputs["dataframe"]
        df = payload["data"]
        
        # Select numeric columns only
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            raise ValueError("No numeric columns found for correlation heatmap")
            
        corr = numeric_df.corr()
        corr_matrix = corr.values
        labels = corr.columns.tolist()
        
        # Store data for lazy widget creation
        title = instance.properties.get("title", "Correlation Heatmap")
        
        widget_data = {
            "type": "correlation_heatmap",
            "matrix": corr_matrix,
            "labels": labels,
            "title": title,
            "properties": dict(instance.properties)  # Pass all visualization properties
        }
        
        graph_id = self.graph_manager.add_widget_data(
            widget_data,
            instance.node_id,
            title,
            "correlation_heatmap"
        )
        
        return NodeExecutionResult(outputs={"graph_output": graph_id})


    def _exec_loss_curve(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        if not CPP_VIZ_AVAILABLE or not CppVizEngine:
            raise ImportError("C++ visualization module not available. Please build the C++ library first.")
        
        model_payload = inputs["model"]
        estimator = model_payload["estimator"]
        
        if hasattr(estimator, "loss_curve_"):
            loss = estimator.loss_curve_
            epochs = np.array(range(len(loss)))
            train_loss = np.array(loss)
            
            # Check for validation loss if available
            val_loss = None
            if hasattr(estimator, "validation_scores_") or hasattr(estimator, "val_loss_"):
                if hasattr(estimator, "val_loss_"):
                    val_loss = np.array(estimator.val_loss_)
                elif hasattr(estimator, "validation_scores_"):
                    # Convert scores to loss (if needed)
                    val_loss = None  # Skip for now
            
            # Apply smoothing if enabled
            if instance.properties.get("smoothing_enabled", "false").lower() == "true":
                train_loss = self._apply_smoothing(train_loss, instance.properties)
                if val_loss is not None:
                    val_loss = self._apply_smoothing(val_loss, instance.properties)
            
            # Store data for lazy widget creation
            title = instance.properties.get("title", "Loss Curve")
            
            widget_data = {
                "type": "loss_curve",
                "epochs": epochs,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "title": title,
                "properties": dict(instance.properties)  # Pass all visualization properties
            }
            
            graph_id = self.graph_manager.add_widget_data(
                widget_data,
                instance.node_id,
                title,
                "loss_curve",
                model_name=model_payload.get("algorithm", "Model")
            )
            
            return NodeExecutionResult(outputs={"graph_output": graph_id})
        else:
            # Fallback for models without loss_curve_
            return NodeExecutionResult(outputs={"graph_output": None})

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

    # Expression evaluation method --------------------------------------------------

    def _exec_expression(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Evaluate a mathematical or logical expression."""
        expression = instance.properties.get("expression", "")
        if not expression or not expression.strip():
            raise ValueError("Expression node requires an expression string")
        
        # Create variables dictionary from inputs and variable_store
        # Input ports provide values (a, b, c, etc.)
        variables: Dict[str, Any] = {}
        
        # Add all inputs as variables (by port name)
        for port_name, value in inputs.items():
            variables[port_name] = value
        
        # Variable store variables are already available via expression_evaluator
        # which has access to variable_store
        
        try:
            result = self.expression_evaluator.evaluate(expression, variables)
            return NodeExecutionResult(outputs={"result": result})
        except Exception as e:
            raise ValueError(f"Error evaluating expression '{expression}': {e}")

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
        """Execute branch node - routes data based on condition."""
        # Get condition from input port or expression property
        condition = inputs.get("condition")
        
        # If condition not provided via port, try to evaluate from expression property
        if condition is None:
            condition_expr = instance.properties.get("condition", "")
            if condition_expr:
                try:
                    variables: Dict[str, Any] = {}
                    # Add variables from variable store and inputs
                    if inputs:
                        variables.update(inputs)
                    condition = self.expression_evaluator.evaluate(condition_expr, variables)
                except Exception as e:
                    raise ValueError(f"Error evaluating branch condition '{condition_expr}': {e}")
            else:
                raise ValueError("Branch node requires a condition input or condition expression")
        
        # Ensure condition is boolean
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
        """Group dataframe by columns and apply aggregations."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Group By requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        
        group_by_cols_json = instance.properties.get("group_by_columns", "[]")
        aggregations_json = instance.properties.get("aggregations", "{}")
        
        try:
            group_by_cols = json.loads(group_by_cols_json)
            aggregations = json.loads(aggregations_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in Group By properties: {e}")
        
        if not isinstance(group_by_cols, list):
            raise ValueError("group_by_columns must be a list")
        if not isinstance(aggregations, dict):
            raise ValueError("aggregations must be a dictionary")
        
        if not group_by_cols:
            raise ValueError("Group By requires at least one column to group by")
        
        # Validate columns exist
        missing_cols = [col for col in group_by_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Group by columns not found: {missing_cols}")
        
        # Group by columns
        grouped = df.groupby(group_by_cols)
        
        # Apply aggregations if specified
        if aggregations:
            # Validate aggregation columns exist
            agg_cols = list(aggregations.keys())
            missing_agg_cols = [col for col in agg_cols if col not in df.columns]
            if missing_agg_cols:
                raise ValueError(f"Aggregation columns not found: {missing_agg_cols}")
            
            # Apply aggregations
            result_df = grouped.agg(aggregations).reset_index()
        else:
            # Default: count rows
            result_df = grouped.size().reset_index(name='count')
        
        return NodeExecutionResult(
            outputs={
                "dataframe": {
                    "data": result_df,
                    "target": None,  # Grouped data typically loses target
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
            }
        )

    def _exec_aggregate(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Compute aggregate statistics on dataframe."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Aggregate requires dataframe input")
        
        df: pd.DataFrame = payload["data"]
        method = instance.properties.get("method", "mean")
        column = instance.properties.get("column", "")
        
        if column and column not in df.columns:
            raise ValueError(f"Column '{column}' not found in dataframe")
        
        # Select column(s) to aggregate
        if column:
            data_to_agg = df[column]
        else:
            # Aggregate all numeric columns
            data_to_agg = df.select_dtypes(include=[np.number])
            if data_to_agg.empty:
                raise ValueError("No numeric columns found for aggregation")
        
        # Apply aggregation method
        method_lower = method.lower()
        if method_lower == "mean":
            result = data_to_agg.mean()
        elif method_lower == "sum":
            result = data_to_agg.sum()
        elif method_lower == "count":
            result = data_to_agg.count()
        elif method_lower == "min":
            result = data_to_agg.min()
        elif method_lower == "max":
            result = data_to_agg.max()
        elif method_lower == "std":
            result = data_to_agg.std()
        elif method_lower == "median":
            result = data_to_agg.median()
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        # Convert to dict if Series, or scalar if single value
        if isinstance(result, pd.Series):
            result = result.to_dict()
        elif pd.isna(result):
            result = None
        else:
            result = float(result)
        
        return NodeExecutionResult(outputs={"result": result})

    def _exec_create_column(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Create a new column using an expression."""
        payload = inputs.get("dataframe")
        if payload is None:
            raise ValueError("Create Column requires dataframe input")
        
        df: pd.DataFrame = payload["data"].copy()
        column_name = instance.properties.get("column_name", "")
        expression = instance.properties.get("expression", "")
        
        if not column_name:
            raise ValueError("Create Column requires a column name")
        
        if not expression:
            raise ValueError("Create Column requires an expression")
        
        if column_name in df.columns:
            overwrite = instance.properties.get("overwrite", "false").lower() == "true"
            if not overwrite:
                raise ValueError(f"Column '{column_name}' already exists. Set 'overwrite' to true to replace it")
        
        # Evaluate expression for each row
        try:
            def evaluate_for_row(row: pd.Series) -> Any:
                row_dict = row.to_dict()
                variables = {**row_dict}
                # Add access to other columns by name
                for col in df.columns:
                    if col not in variables:
                        variables[col] = row[col]
                return self.expression_evaluator.evaluate(expression, variables)
            
            new_column = df.apply(evaluate_for_row, axis=1)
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
        """Select best features using various methods."""
        train_payload = inputs.get("train")
        test_payload = inputs.get("test")
        if train_payload is None or test_payload is None:
            raise ValueError("Feature Selection requires train/test data")
        
        method = instance.properties.get("method", "select_k_best")
        k = int(instance.properties.get("k", "10"))
        problem_type = train_payload.get("problem_type") or test_payload.get("problem_type") or "classification"
        
        X_train = train_payload["X"]
        y_train = train_payload["y"]
        X_test = test_payload["X"]
        
        # Ensure X_train and X_test are DataFrames
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        
        # Apply feature selection
        try:
            if method == "select_k_best":
                score_func = f_classif if problem_type == "classification" else f_regression
                selector = SelectKBest(score_func=score_func, k=min(k, X_train.shape[1]))
                X_train_selected = selector.fit_transform(X_train, y_train)
                X_test_selected = selector.transform(X_test)
                selected_features = X_train.columns[selector.get_support()].tolist()
                
            elif method == "rfe":
                # Use a simple base estimator for RFE
                base_estimator = LogisticRegression(max_iter=1000, random_state=42) if problem_type == "classification" else LinearRegression()
                selector = RFE(estimator=base_estimator, n_features_to_select=min(k, X_train.shape[1]))
                X_train_selected = selector.fit_transform(X_train, y_train)
                X_test_selected = selector.transform(X_test)
                selected_features = X_train.columns[selector.get_support()].tolist()
                
            else:
                raise ValueError(f"Unknown feature selection method: {method}")
            
            # Convert back to DataFrame with selected columns
            if isinstance(X_train_selected, np.ndarray):
                X_train_selected = pd.DataFrame(X_train_selected, columns=selected_features, index=X_train.index)
            if isinstance(X_test_selected, np.ndarray):
                X_test_selected = pd.DataFrame(X_test_selected, columns=selected_features, index=X_test.index)
            
        except Exception as e:
            raise ValueError(f"Feature Selection failed: {e}")
        
        return NodeExecutionResult(
            outputs={
                "train": {
                    "X": X_train_selected,
                    "y": y_train,
                    "problem_type": problem_type,
                    "dataset_id": train_payload.get("dataset_id"),
                    "dataset_name": train_payload.get("dataset_name"),
                    "raw_schema": train_payload.get("raw_schema"),
                    "encoded_columns": selected_features,
                    "preprocessors": train_payload.get("preprocessors", []),
                },
                "test": {
                    "X": X_test_selected,
                    "y": test_payload["y"],
                    "problem_type": problem_type,
                    "dataset_id": test_payload.get("dataset_id"),
                    "dataset_name": test_payload.get("dataset_name"),
                    "raw_schema": test_payload.get("raw_schema"),
                    "encoded_columns": selected_features,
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
            "statistics": stats_dict,
            "console_output": console_output
        })
    
    def _exec_breakpoint(self, instance: NodeInstance, inputs: Dict[str, Any]) -> NodeExecutionResult:
        """Execute Breakpoint node - pauses pipeline execution if 'Stop' is selected."""
        input_data = inputs.get("input")
        ignore_setting = instance.properties.get("ignore", "Stop")
        
        # If "Ignore" is set, just pass through
        if ignore_setting == "Ignore":
            return NodeExecutionResult(outputs={"output": input_data})
        
        # "Stop" is selected - pause execution
        self._paused = True
        self._pause_node_id = instance.node_id
        
        # Store execution state for resume
        # Note: The actual pause will be handled in the run() method
        # This just signals that we should pause
        
        return NodeExecutionResult(outputs={"output": input_data})
    
    def is_paused(self) -> bool:
        """Check if pipeline execution is paused."""
        return self._paused
    
    def request_resume(self) -> None:
        """Request to resume from pause."""
        self._resume_requested = True
        self._paused = False
        self._pause_node_id = None
    
    def get_pause_node_id(self) -> Optional[str]:
        """Get the node ID where execution is paused."""
        return self._pause_node_id
    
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
        """Execute feature encoder node."""
        df_input = inputs.get("dataframe", {})
        if not isinstance(df_input, dict) or "data" not in df_input:
            raise ValueError("Feature Encoder requires a dataframe input")
        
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
        """Execute hyperparameter tuner node."""
        train_input = inputs.get("train", {})
        test_input = inputs.get("test", {})
        
        if not isinstance(train_input, dict) or "X" not in train_input:
            raise ValueError("Hyperparameter Tuner requires train input")
        
        X_train = train_input["X"]
        y_train = train_input["y"]
        X_test = test_input.get("X", X_train.iloc[:0].copy()) if isinstance(test_input, dict) else X_train.iloc[:0].copy()
        y_test = test_input.get("y_true", test_input.get("y", y_train.iloc[:0] if hasattr(y_train, 'iloc') else [])) if isinstance(test_input, dict) else y_train.iloc[:0] if hasattr(y_train, 'iloc') else []
        problem_type = train_input.get("problem_type", "classification")
        
        tuning_method = instance.properties.get("tuning_method", "grid_search")
        
        # Auto-detect model type from connections if not set or invalid
        model_type = instance.properties.get("model_type", "none")
        if model_type == "none" or model_type not in ["random_forest", "svm", "logistic_regression", "linear_regression", 
                                                       "gradient_boosting", "adaboost", "knn", "naive_bayes", 
                                                       "kmeans"]:
            # Try to detect from base_model input
            base_model_input = inputs.get("base_model", {})
            if isinstance(base_model_input, dict) and "algorithm" in base_model_input:
                algorithm = base_model_input["algorithm"]
                # Map algorithm names to model types
                algorithm_to_type = {
                    "random_forest": "random_forest",
                    "svm": "svm",
                    "logistic_regression": "logistic_regression",
                    "linear_regression": "linear_regression",
                    "gradient_boosting": "gradient_boosting",
                    "adaboost": "adaboost",
                    "knn": "knn",
                    "naive_bayes": "naive_bayes",
                    "kmeans": "kmeans",
                }
                model_type = algorithm_to_type.get(algorithm, "random_forest")
            else:
                # Fallback: try to detect from graph connections
                if hasattr(self, 'graph_manager') and self.graph_manager:
                    graph = self.graph_manager.get_graph()
                    if graph:
                        model_type = self._detect_model_type_from_graph(instance, graph) or "random_forest"
                else:
                    model_type = "random_forest"
        
        cv_folds = int(instance.properties.get("cv_folds", "5"))
        scoring = instance.properties.get("scoring", "accuracy" if problem_type == "classification" else "r2")
        
        # Create base model
        model = self._create_base_model(model_type, problem_type, {})
        
        # Parameter grid (simplified - can be enhanced)
        param_grid = self._get_default_param_grid(model_type, problem_type)
        
        if tuning_method == "grid_search":
            search = GridSearchCV(model, param_grid, cv=cv_folds, scoring=scoring, n_jobs=-1)
        elif tuning_method == "random_search":
            from scipy.stats import randint, uniform
            n_iter = int(instance.properties.get("n_iter", "20"))
            search = RandomizedSearchCV(model, param_grid, n_iter=n_iter, cv=cv_folds, scoring=scoring, n_jobs=-1, random_state=42)
        else:
            raise ValueError(f"Unknown tuning method: {tuning_method}")
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        predictions = best_model.predict(X_test)
        
        return NodeExecutionResult(
            outputs={
                "model": {
                    "estimator": best_model,
                    "X_test": X_test,
                    "y_true": y_test,
                    "predictions": predictions,
                    "problem_type": problem_type,
                    "algorithm": f"{model_type}_tuned",
                },
                "best_params": search.best_params_,
            }
        )
    
    def _detect_model_type_from_graph(self, instance: NodeInstance, graph: GraphModel) -> Optional[str]:
        """Detect model type from graph connections."""
        MODEL_TYPE_MAP = {
            "random_forest": "random_forest",
            "svm": "svm",
            "logistic_regression": "logistic_regression",
            "linear_regression": "linear_regression",
            "gradient_boosting": "gradient_boosting",
            "adaboost": "adaboost",
            "knn": "knn",
            "naive_bayes": "naive_bayes",
            "kmeans": "kmeans",
        }
        
        # Check for connections to base_model input port
        for connection in graph.connections:
            if connection.target_node == instance.node_id and connection.target_port == "base_model":
                source_node = graph.nodes.get(connection.source_node)
                if source_node and source_node.definition.type_name in MODEL_TYPE_MAP:
                    return MODEL_TYPE_MAP[source_node.definition.type_name]
        
        # Also check if any model node outputs to this node
        for connection in graph.connections:
            if connection.target_node == instance.node_id:
                source_node = graph.nodes.get(connection.source_node)
                if source_node and source_node.definition.type_name in MODEL_TYPE_MAP:
                    # Check if this is a model output port
                    for output_port in source_node.definition.outputs:
                        if output_port.name == "model" and connection.source_port == "model":
                            return MODEL_TYPE_MAP[source_node.definition.type_name]
        
        return None
    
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
        
        X_train, y_train, detected_problem_type, target_col = self._prepare_model_data(instance, train_input)
        
        if y_train is None:
            raise ValueError("Target column not found in training data")
            
        if test_input:
            X_test, y_test, _, _ = self._prepare_model_data(instance, test_input, target_col=target_col, is_test=True)
        else:
            X_test = X_train.iloc[:0].copy()
            y_test = y_train.iloc[:0].copy()
        
        # Use explicit regression checkbox from node properties, fallback to detected or auto-detect
        is_regression = instance.properties.get("regression", "false") == "true"
        if is_regression:
            problem_type = "regression"
        elif detected_problem_type:
            problem_type = detected_problem_type
        else:
            unique_values = len(y_train.unique())
            problem_type = "classification" if unique_values <= 20 or y_train.dtype == "object" else "regression"
        
        n_estimators = int(instance.properties.get("n_estimators", "100"))
        max_depth = int(instance.properties.get("max_depth", "6")) if instance.properties.get("max_depth") else 6
        learning_rate = float(instance.properties.get("learning_rate", "0.1"))
        random_state = int(instance.properties.get("random_state", "42"))
        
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
        
        X_train, y_train, detected_problem_type, target_col = self._prepare_model_data(instance, train_input)
        
        if y_train is None:
            raise ValueError("Target column not found in training data")
            
        if test_input:
            X_test, y_test, _, _ = self._prepare_model_data(instance, test_input, target_col=target_col, is_test=True)
        else:
            X_test = X_train.iloc[:0].copy()
            y_test = y_train.iloc[:0].copy()
        
        # Use explicit regression checkbox from node properties, fallback to detected or auto-detect
        is_regression = instance.properties.get("regression", "false") == "true"
        if is_regression:
            problem_type = "regression"
        elif detected_problem_type:
            problem_type = detected_problem_type
        else:
            unique_values = len(y_train.unique())
            problem_type = "classification" if unique_values <= 20 or y_train.dtype == "object" else "regression"
        
        n_estimators = int(instance.properties.get("n_estimators", "100"))
        max_depth = int(instance.properties.get("max_depth", "-1")) if instance.properties.get("max_depth") else -1
        learning_rate = float(instance.properties.get("learning_rate", "0.1"))
        random_state = int(instance.properties.get("random_state", "42"))
        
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
        
        X_train, y_train, detected_problem_type, target_col = self._prepare_model_data(instance, train_input)
        
        if y_train is None:
            raise ValueError("Target column not found in training data")
            
        if test_input:
            X_test, y_test, _, _ = self._prepare_model_data(instance, test_input, target_col=target_col, is_test=True)
        else:
            X_test = X_train.iloc[:0].copy()
            y_test = y_train.iloc[:0].copy()
        
        # Use explicit regression checkbox from node properties, fallback to detected or auto-detect
        is_regression = instance.properties.get("regression", "false") == "true"
        if is_regression:
            problem_type = "regression"
        elif detected_problem_type:
            problem_type = detected_problem_type
        else:
            unique_values = len(y_train.unique())
            problem_type = "classification" if unique_values <= 20 or y_train.dtype == "object" else "regression"
        
        n_estimators = int(instance.properties.get("n_estimators", "100"))
        max_depth = int(instance.properties.get("max_depth", "6")) if instance.properties.get("max_depth") else 6
        learning_rate = float(instance.properties.get("learning_rate", "0.1"))
        random_state = int(instance.properties.get("random_state", "42"))
        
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
            
            # Create SHAP summary plot using C++ backend
            if not CPP_VIZ_AVAILABLE or not CppVizEngine:
                raise ImportError("C++ visualization module not available. Please build the C++ library first.")
            
            # Calculate mean absolute SHAP values for feature importance
            if len(shap_values.shape) == 2:
                mean_shap = np.abs(shap_values).mean(0)
                feature_names = X_sample.columns.tolist() if hasattr(X_sample, 'columns') else [f"Feature {i}" for i in range(len(mean_shap))]
                
                # Sort by importance (descending)
                sorted_idx = np.argsort(mean_shap)[::-1]
                sorted_features = [feature_names[i] for i in sorted_idx]
                sorted_shap = mean_shap[sorted_idx].tolist()
                
                # Use scatter plot to create horizontal bar chart effect
                # x = SHAP values, y = feature indices (reversed for top-to-bottom display)
                feature_indices = np.arange(len(sorted_shap), dtype=float)
                # Reverse y-axis so most important features are at top
                feature_indices = len(sorted_shap) - 1 - feature_indices
                
                # Create widget data for C++ scatter plot (horizontal bar chart)
                title = instance.properties.get("title", "SHAP Feature Importance")
                widget_data = {
                    "type": "scatter_plot",
                    "x": sorted_shap,
                    "y": feature_indices.tolist(),
                    "colors": None,
                    "is_3d": False,
                    "title": title,
                    "properties": dict(instance.properties),
                    "feature_labels": sorted_features,  # Store labels for potential future use
                }
                
                graph_id = self.graph_manager.add_widget_data(
                    widget_data,
                    instance.node_id,
                    title,
                    "shap_plot",
                    features_used=sorted_features,
                    model_name=model_input.get("algorithm", "Model")
                )
            else:
                # Fallback: create empty scatter plot with message
                widget_data = {
                    "type": "scatter_plot",
                    "x": [],
                    "y": [],
                    "colors": None,
                    "is_3d": False,
                    "title": "SHAP Explanation",
                    "properties": dict(instance.properties),
                }
                
                graph_id = self.graph_manager.add_widget_data(
                    widget_data,
                    instance.node_id,
                    "SHAP Explanation",
                    "shap_plot",
                    model_name=model_input.get("algorithm", "Model")
                )
            
            return NodeExecutionResult(
                outputs={
                    "graph_output": graph_id,
                }
            )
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
                return SVR(**{k: v for k, v in default_params.items() if k in ["kernel", "C", "gamma"]})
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
        else:
            # Default to Random Forest
            if problem_type == "regression":
                from sklearn.ensemble import RandomForestRegressor
                return RandomForestRegressor(random_state=42)
            return RandomForestClassifier(random_state=42)
