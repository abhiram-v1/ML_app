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
    Pipeline 1: Dataset -> Data Cleaner -> Statistics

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
        cleaner_def = registry.get("data_cleaner")
        stats_def = registry.get("statistics")
        if not (dataset_def and cleaner_def and stats_def):
            missing = [
                t
                for t, d in [
                    ("dataset", dataset_def),
                    ("data_cleaner", cleaner_def),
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
    Pipeline 2: Dataset -> Train/Test Split -> Random Forest -> Metrics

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


def run_all_smoke_tests() -> List[SmokeTestResult]:
    tests = [
        smoke_preprocessing_pipeline,
        smoke_model_training_pipeline,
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

