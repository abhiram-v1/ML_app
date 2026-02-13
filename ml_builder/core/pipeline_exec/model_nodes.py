from __future__ import annotations

from typing import Dict, Any, Tuple

import numpy as np

from ml_builder.core.nodes import NodeInstance
from ml_builder.core.pipeline import NodeExecutionResult, GraphModel


def exec_random_forest(
    executor: Any, instance: NodeInstance, inputs: Dict[str, Any]
) -> NodeExecutionResult:
    """Executor logic for the 'random_forest' node."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    train_payload = inputs.get("train")
    test_payload = inputs.get("test")
    if train_payload is None or test_payload is None:
        raise ValueError("Random Forest requires train/test data")

    # Handle target selection and encoding if needed
    X_train, y_train, problem_type, target_col = executor._prepare_model_data(instance, train_payload)
    X_test, y_test, _, _ = executor._prepare_model_data(instance, test_payload, target_col=target_col, is_test=True)

    # If problem type not set in payload or instance, default to classification
    if not problem_type:
        problem_type = "classification"

    n_estimators = int(instance.properties.get("n_estimators", 200))
    max_depth = instance.properties.get("max_depth")
    random_state = int(instance.properties.get("random_state", 42))

    # Use GPU if available and requested
    if executor.device == "gpu" and getattr(executor, "CUML_IMPORTED", False) and getattr(executor, "cuml", None) is not None:
        from cuml.ensemble import RandomForestClassifier as cuRFClassifier  # type: ignore[import-untyped]
        from cuml.ensemble import RandomForestRegressor as cuRFRegressor  # type: ignore[import-untyped]

        X_train_gpu = executor._convert_to_gpu(X_train)
        y_train_gpu = executor._convert_to_gpu(y_train)
        X_test_gpu = executor._convert_to_gpu(X_test)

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
        predictions = executor._convert_to_cpu(predictions_gpu)
    else:
        if problem_type == "regression":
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

    model_payload: Dict[str, Any] = {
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
    executor._save_model_if_requested(instance, model_payload, "RandomForest")
    return NodeExecutionResult(outputs={"model": model_payload})


def exec_metrics(
    executor: Any, instance: NodeInstance, inputs: Dict[str, Any], graph: GraphModel
) -> NodeExecutionResult:
    """Executor logic for the 'metrics' node."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        silhouette_score,
    )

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
                if hasattr(executor, "_current_port_values") and source_key in executor._current_port_values:
                    model_inputs.append(executor._current_port_values[source_key])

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
    return NodeExecutionResult(
        outputs={
            "results": metrics_dict if len(metrics_dict) > 1 else all_metrics_results[0] if all_metrics_results else {},
            "all_models": metrics_dict,
        }
    )

