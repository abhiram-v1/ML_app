from __future__ import annotations

from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd

from ml_builder.core.dataset_manager import DatasetManager
from ml_builder.core.nodes import NodeInstance, PortDirection
from ml_builder.core.pipeline import NodeExecutionResult, GraphModel


def exec_dataset(executor: Any, instance: NodeInstance) -> NodeExecutionResult:
    """Executor logic for the 'dataset' node.

    This is extracted from PipelineExecutor._exec_dataset and uses the
    executor's DatasetManager instance.
    """
    datasets: DatasetManager = executor.datasets

    dataset_id = instance.properties.get("dataset_id")
    if not dataset_id:
        raise ValueError("Dataset node missing dataset reference")
    ref = datasets.get_dataset(dataset_id)
    if ref is None:
        raise ValueError("Dataset not found")

    # No auto-inference of target - only use explicitly set target column
    target_column = instance.properties.get("target_column") or None

    # Handle row limit
    row_limit_str = instance.properties.get("row_limit", "0")
    try:
        row_limit = int(row_limit_str)
    except (ValueError, TypeError):
        row_limit = 0
    
    df = ref.dataframe.copy()
    if row_limit > 0:
        df = df.iloc[:row_limit]

    # If target is present, drop it from feature frame for schema
    if target_column and target_column in df.columns:
        feature_frame = df.drop(columns=[target_column], errors="ignore").copy()
    else:
        feature_frame = df.copy()

    raw_schema = []
    for column in feature_frame.columns:
        series = feature_frame[column]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        entry: Dict[str, Any] = {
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
                "data": df,
                "target": target_column,
                "problem_type": ref.problem_type,
                "dataset_id": dataset_id,
                "dataset_name": ref.name,
                "raw_schema": raw_schema,
                "preprocessors": [],
            }
        }
    )


def exec_missing_values(
    executor: Any, instance: NodeInstance, inputs: Dict[str, Any]
) -> NodeExecutionResult:
    """Executor logic for the 'missing_values' node."""
    payload = inputs.get("dataframe")
    if payload is None:
        raise ValueError("Missing Values requires dataframe input")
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


def exec_train_test_split(
    executor: Any, instance: NodeInstance, inputs: Dict[str, Any]
) -> NodeExecutionResult:
    """Executor logic for the 'train_test_split' node."""
    from sklearn.model_selection import train_test_split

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
            random_state=random_state,
        )
        # Pass full dataframe as X, None as y
        X_train = train_df
        X_test = test_df
        y_train = None
        y_test = None
        encoded_columns = []

    base_payload: Dict[str, Any] = {
        "problem_type": problem_type,
        "dataset_id": dataset_id,
        "dataset_name": payload.get("dataset_name", ""),
        "raw_schema": payload.get("raw_schema", []),
        "encoded_columns": encoded_columns,
        "preprocessors": list(payload.get("preprocessors", [])),
        "target_column": target_column,  # Pass target info if available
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

