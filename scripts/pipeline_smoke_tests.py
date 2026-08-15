from __future__ import annotations

"""
Pipeline smoke / golden-run tests.

Run from the project root:

    python -m scripts.pipeline_smoke_tests

These tests are intentionally small and UI-independent. They are meant to
catch regressions when refactoring `ml_builder/core/pipeline.py` by:

- Building minimal in-memory graphs (no Qt, no files required)
- Executing them via `PipelineExecutor.run(...)`
- Asserting:
  - No crashes
  - Node statuses are SUCCESS
  - Key outputs are present and well-formed
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from ml_builder.core.dataset_manager import DatasetManager, DatasetRef
from ml_builder.core.graph_model import GraphModel
from ml_builder.core.graph_manager import GraphManager
from ml_builder.core.model_store import ModelStore
from ml_builder.core.nodes import (
    Connection,
    NodeDefinition,
    NodeInstance,
    NodeRegistry,
    NodeStatus,
    PortDirection,
    PortSpec,
    build_default_registry,
)
from ml_builder.core.pipeline import ExecutionOutcome, PipelineExecutor


@dataclass
class SmokeTestResult:
    name: str
    success: bool
    message: str = ""


def _create_in_memory_dataset_manager() -> Tuple[DatasetManager, str]:
    """
    Create a DatasetManager with a single in-memory dataset registered.

    Returns:
        (datasets, dataset_id)
    """
    # Use a dedicated config dir under the project to avoid clobbering real user data
    tmp_config_dir = Path(".smoke_test_datasets")
    datasets = DatasetManager(config_dir=tmp_config_dir)

    # Small classification dataset
    df = pd.DataFrame(
        {
            "feature1": np.random.randn(200),
            "feature2": np.random.randn(200),
            "target": np.random.randint(0, 2, size=200),
        }
    )

    dataset_id = "smoke_dataset_001"
    ref = DatasetRef(
        dataset_id=dataset_id,
        name="smoke_dataset",
        source_path=Path("smoke_dataset.csv"),
        dataframe=df,
        target_column="target",
        problem_type="classification",
        problem_source="manual",
        analysis_warning=None,
        intent_label=None,
        archived=False,
    )

    # Inject directly without touching on-disk metadata to keep the test fast
    datasets._datasets[dataset_id] = ref  # type: ignore[attr-defined]

    return datasets, dataset_id


def _create_basic_registry() -> NodeRegistry:
    """
    Build a NodeRegistry that contains at least the nodes needed for smoke tests.

    We start from build_default_registry() and ensure required node types exist.
    """
    registry = build_default_registry()

    def ensure_definition(defn: NodeDefinition) -> None:
        if registry.get(defn.type_name) is None:
            registry.register(defn)

    # Metrics node (may already be registered, but ensure for robustness)
    ensure_definition(
        NodeDefinition(
            type_name="metrics",
            display_name="Metrics",
            category="Analysis",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "any", PortDirection.INPUT),
            ],
            outputs=[PortSpec("results", "any", PortDirection.OUTPUT)],
        )
    )

    # Random forest node (simplified definition; execution logic lives in pipeline.py)
    ensure_definition(
        NodeDefinition(
            type_name="random_forest",
            display_name="Random Forest",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )

    # Statistics is already in build_default_registry, but we keep the pattern consistent
    return registry


def _assert_successful_outcome(outcome: ExecutionOutcome, graph: GraphModel, test_name: str) -> None:
    if not outcome.success:
        raise AssertionError(f"{test_name}: outcome.success is False: {outcome.message}")


def smoke_preprocessing_pipeline() -> SmokeTestResult:
    """
    Pipeline 1: Load Dataset -> Handle Missing Values -> Calculate Statistics

    Verifies:
    - Basic graph execution
    - Dataframe payload propagation
    - Non-model analysis nodes
    """
    name = "preprocessing_pipeline"
    try:
        datasets, dataset_id = _create_in_memory_dataset_manager()
        registry = _create_basic_registry()
        graph_manager = GraphManager()
        model_store = ModelStore(base_dir=Path(".smoke_test_models"))

        # Build graph
        graph = GraphModel()

        dataset_def = registry.get("dataset")
        cleaner_def = registry.get("missing_values")
        stats_def = registry.get("statistics")
        if not (dataset_def and cleaner_def and stats_def):
            missing = [
                t
                for t, d in [
                    ("dataset", dataset_def),
                    ("missing_values", cleaner_def),
                    ("statistics", stats_def),
                ]
                if d is None
            ]
            raise RuntimeError(f"Missing node definitions: {', '.join(missing)}")

        dataset_node = NodeInstance(
            node_id="n_dataset",
            definition=dataset_def,
            properties={
                "dataset_id": dataset_id,
                "target_column": "target",
            },
            position=(0.0, 0.0),
        )

        cleaner_node = NodeInstance(
            node_id="n_cleaner",
            definition=cleaner_def,
            properties={"strategy": "auto"},
            position=(200.0, 0.0),
        )

        stats_node = NodeInstance(
            node_id="n_stats",
            definition=stats_def,
            properties={},
            position=(400.0, 0.0),
        )

        graph.add_node(dataset_node)
        graph.add_node(cleaner_node)
        graph.add_node(stats_node)

        # Connect dataset.dataframe -> cleaner.dataframe -> statistics.dataframe
        graph.add_connection(
            Connection(
                source_node="n_dataset",
                source_port="dataframe",
                target_node="n_cleaner",
                target_port="dataframe",
            )
        )
        graph.add_connection(
            Connection(
                source_node="n_cleaner",
                source_port="dataframe",
                target_node="n_stats",
                target_port="dataframe",
            )
        )

        executor = PipelineExecutor(datasets=datasets, registry=registry, graph_manager=graph_manager, model_store=model_store)
        outcome = executor.run(graph)

        _assert_successful_outcome(outcome, graph, name)
        return SmokeTestResult(name=name, success=True)
    except Exception as exc:  # noqa: BLE001
        return SmokeTestResult(name=name, success=False, message=str(exc))


def smoke_model_training_pipeline() -> SmokeTestResult:
    """
    Pipeline 2: Load Dataset -> Split Dataset -> Random Forest -> Metrics

    Verifies:
    - Model nodes execute without crashing
    - Metrics node computes outputs based on model predictions
    """
    name = "model_training_pipeline"
    try:
        datasets, dataset_id = _create_in_memory_dataset_manager()
        registry = _create_basic_registry()
        graph_manager = GraphManager()
        model_store = ModelStore(base_dir=Path(".smoke_test_models"))

        graph = GraphModel()

        dataset_def = registry.get("dataset")
        split_def = registry.get("train_test_split")
        rf_def = registry.get("random_forest")
        metrics_def = registry.get("metrics")
        if not (dataset_def and split_def and rf_def and metrics_def):
            missing = [
                t
                for t, d in [
                    ("dataset", dataset_def),
                    ("train_test_split", split_def),
                    ("random_forest", rf_def),
                    ("metrics", metrics_def),
                ]
                if d is None
            ]
            raise RuntimeError(f"Missing node definitions: {', '.join(missing)}")

        dataset_node = NodeInstance(
            node_id="m_dataset",
            definition=dataset_def,
            properties={
                "dataset_id": dataset_id,
                "target_column": "target",
            },
            position=(0.0, 0.0),
        )

        split_node = NodeInstance(
            node_id="m_split",
            definition=split_def,
            properties={
                # Use defaults for test_size/shuffle/etc.; pipeline.py has defaults
            },
            position=(200.0, 0.0),
        )

        rf_node = NodeInstance(
            node_id="m_rf",
            definition=rf_def,
            properties={
                # Explicitly select target column as required by training nodes
                "target_column": "target",
            },
            position=(400.0, 0.0),
        )

        metrics_node = NodeInstance(
            node_id="m_metrics",
            definition=metrics_def,
            properties={},
            position=(600.0, 0.0),
        )

        graph.add_node(dataset_node)
        graph.add_node(split_node)
        graph.add_node(rf_node)
        graph.add_node(metrics_node)

        # dataset.dataframe -> split.dataframe
        graph.add_connection(
            Connection(
                source_node="m_dataset",
                source_port="dataframe",
                target_node="m_split",
                target_port="dataframe",
            )
        )

        # split.train/test -> rf.train/test
        graph.add_connection(
            Connection(
                source_node="m_split",
                source_port="train",
                target_node="m_rf",
                target_port="train",
            )
        )
        graph.add_connection(
            Connection(
                source_node="m_split",
                source_port="test",
                target_node="m_rf",
                target_port="test",
            )
        )

        # rf.model -> metrics.model
        graph.add_connection(
            Connection(
                source_node="m_rf",
                source_port="model",
                target_node="m_metrics",
                target_port="model",
            )
        )

        executor = PipelineExecutor(datasets=datasets, registry=registry, graph_manager=graph_manager, model_store=model_store)
        outcome = executor.run(graph)

        _assert_successful_outcome(outcome, graph, name)
        return SmokeTestResult(name=name, success=True)
    except Exception as exc:  # noqa: BLE001
        return SmokeTestResult(name=name, success=False, message=str(exc))


def smoke_expression_filtering_pipeline() -> SmokeTestResult:
    """Verify expression inputs for Filter Rows and Keep Columns."""
    name = "expression_filtering_pipeline"
    try:
        datasets, _ = _create_in_memory_dataset_manager()
        registry = _create_basic_registry()
        executor = PipelineExecutor(
            datasets=datasets,
            registry=registry,
            graph_manager=GraphManager(),
            model_store=ModelStore(base_dir=Path(".smoke_test_models")),
        )

        filter_def = registry.get("filter_rows")
        select_def = registry.get("select_columns")
        expression_def = registry.get("derived_expression")
        if not (filter_def and select_def and expression_def):
            raise RuntimeError("Missing expression filtering node definitions")

        for definition in (filter_def, select_def):
            input_names = {port.name for port in definition.inputs}
            if "expression" not in input_names:
                raise AssertionError(
                    f"{definition.type_name} is missing its expression input"
                )

        df = pd.DataFrame(
            {
                "age": [19, 34, 52, 41],
                "income": [25000.0, 72000.0, np.nan, 91000.0],
                "segment": ["student", "pro", "pro", "pro"],
                "target": [0, 1, 0, 1],
            }
        )
        payload = {
            "data": df,
            "target": "target",
            "problem_type": "classification",
            "dataset_id": "expression_smoke",
            "dataset_name": "expression_smoke",
            "preprocessors": [],
        }

        row_expression_node = NodeInstance(
            node_id="expr_rows",
            definition=expression_def,
            properties={
                "columns": "age, segment",
                "expression": 'age >= 34 and segment == "pro"',
            },
        )
        row_expression = executor._exec_derived_expression(  # noqa: SLF001
            row_expression_node,
            {},
        ).outputs["expression"]
        filtered = executor._exec_filter_rows(  # noqa: SLF001
            NodeInstance("filter", filter_def),
            {"dataframe": payload, "expression": row_expression},
        ).outputs["dataframe"]["data"]
        if filtered["age"].tolist() != [34, 52, 41]:
            raise AssertionError("Connected Filter Rows expression returned wrong rows")

        select_expression_node = NodeInstance(
            node_id="expr_columns",
            definition=expression_def,
            properties={
                "columns": "",
                "expression": (
                    'is_numeric and null_ratio < 0.2 '
                    'and not starts_with(name, "tar")'
                ),
            },
        )
        select_expression = executor._exec_derived_expression(  # noqa: SLF001
            select_expression_node,
            {},
        ).outputs["expression"]
        selected = executor._exec_select_columns(  # noqa: SLF001
            NodeInstance("select", select_def),
            {"dataframe": payload, "expression": select_expression},
        ).outputs["dataframe"]["data"]
        if selected.columns.tolist() != ["age", "target"]:
            raise AssertionError(
                f"Metadata selection returned {selected.columns.tolist()}"
            )

        explicit = executor._exec_select_columns(  # noqa: SLF001
            NodeInstance("select_explicit", select_def),
            {"dataframe": payload, "expression": '["segment", "age"]'},
        ).outputs["dataframe"]["data"]
        if explicit.columns.tolist() != ["segment", "age", "target"]:
            raise AssertionError("Explicit expression selection returned wrong columns")

        legacy = executor._exec_filter_rows(  # noqa: SLF001
            NodeInstance(
                "filter_legacy",
                filter_def,
                properties={
                    "filter_column": "age",
                    "filter_operator": ">",
                    "filter_value": "40",
                },
            ),
            {"dataframe": payload},
        ).outputs["dataframe"]["data"]
        if legacy["age"].tolist() != [52, 41]:
            raise AssertionError("Legacy Filter Rows controls no longer work")

        return SmokeTestResult(name=name, success=True)
    except Exception as exc:  # noqa: BLE001
        return SmokeTestResult(name=name, success=False, message=str(exc))


def smoke_statistical_analysis_nodes() -> SmokeTestResult:
    """Verify focused analysis nodes, structured outputs, and automatic test selection."""
    name = "statistical_analysis_nodes"
    try:
        registry = _create_basic_registry()
        required_types = {
            "statistics",
            "correlation_analysis",
            "distribution_analysis",
            "relationship_test",
        }
        missing = sorted(node_type for node_type in required_types if registry.get(node_type) is None)
        if missing:
            raise RuntimeError(f"Missing analysis node definitions: {', '.join(missing)}")

        datasets, _ = _create_in_memory_dataset_manager()
        executor = PipelineExecutor(
            datasets=datasets,
            registry=registry,
            graph_manager=GraphManager(),
            model_store=ModelStore(base_dir=Path(".smoke_test_models")),
        )
        if not required_types.issubset(executor._executors):  # noqa: SLF001
            raise AssertionError("One or more analysis nodes are missing executor dispatch entries")

        rng = np.random.default_rng(42)
        x = np.arange(1.0, 81.0)
        df = pd.DataFrame(
            {
                "x": x,
                "y": 2.0 * x + rng.normal(0.0, 1.0, size=x.size),
                "value": x + rng.normal(0.0, 2.0, size=x.size),
                "group": np.where(x <= 40, "low", "high"),
                "category": np.where((x.astype(int) % 2) == 0, "even", "odd"),
            }
        )
        payload = {"data": df, "dataset_name": "statistics_smoke", "target": None}

        correlation_def = registry.get("correlation_analysis")
        correlation = executor._exec_correlation_analysis(  # noqa: SLF001
            NodeInstance(
                "analysis_correlation",
                correlation_def,
                properties={"columns": "x,y", "method": "pearson", "min_absolute_correlation": "0.5"},
            ),
            {"dataframe": payload},
        ).outputs["correlations"]
        if correlation["matrix"]["x"]["y"] < 0.99:
            raise AssertionError("Correlation Analysis returned an unexpected coefficient")
        if not correlation["strongest_pairs"]:
            raise AssertionError("Correlation Analysis did not rank strong pairs")

        distribution_def = registry.get("distribution_analysis")
        distribution = executor._exec_distribution_analysis(  # noqa: SLF001
            NodeInstance(
                "analysis_distribution",
                distribution_def,
                properties={"columns": "x,value", "normality_test": "none", "alpha": "0.05"},
            ),
            {"dataframe": payload},
        ).outputs["distributions"]
        if distribution["distributions"]["x"]["count"] != len(df):
            raise AssertionError("Distribution Analysis returned the wrong sample count")
        if "skewness" not in distribution["distributions"]["value"]:
            raise AssertionError("Distribution Analysis omitted shape statistics")

        relationship_def = registry.get("relationship_test")
        relationship = executor._exec_relationship_test(  # noqa: SLF001
            NodeInstance(
                "analysis_relationship",
                relationship_def,
                properties={"column_a": "x", "column_b": "y", "test": "auto", "alpha": "0.05"},
            ),
            {"dataframe": payload},
        ).outputs["test_result"]
        if relationship["test"] != "pearson" or not relationship["significant"]:
            raise AssertionError("Relationship Test did not select/significantly evaluate Pearson correlation")

        grouped_relationship = executor._exec_relationship_test(  # noqa: SLF001
            NodeInstance(
                "analysis_group_relationship",
                relationship_def,
                properties={"column_a": "value", "column_b": "group", "test": "auto", "alpha": "0.05"},
            ),
            {"dataframe": payload},
        ).outputs["test_result"]
        if grouped_relationship["test"] != "independent_t" or not grouped_relationship["significant"]:
            raise AssertionError("Relationship Test did not select/significantly evaluate a two-group test")

        return SmokeTestResult(name=name, success=True)
    except Exception as exc:  # noqa: BLE001
        return SmokeTestResult(name=name, success=False, message=str(exc))


def run_all_smoke_tests() -> List[SmokeTestResult]:
    tests = [
        smoke_preprocessing_pipeline,
        smoke_model_training_pipeline,
        smoke_expression_filtering_pipeline,
        smoke_statistical_analysis_nodes,
    ]
    results: List[SmokeTestResult] = []
    for fn in tests:
        result = fn()
        results.append(result)
    return results


def main() -> int:
    results = run_all_smoke_tests()
    failed = [r for r in results if not r.success]

    print("=" * 60)
    print("Pipeline smoke tests")
    print("=" * 60)
    for r in results:
        status = "OK" if r.success else "FAIL"
        print(f"- {r.name}: {status}")
        if not r.success and r.message:
            print(f"  Reason: {r.message}")

    if failed:
        print("\nAt least one smoke test FAILED.")
        return 1

    print("\nAll smoke tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

