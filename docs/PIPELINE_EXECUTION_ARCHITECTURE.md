# Pipeline Execution Architecture (Aurora ML Builder)

This document describes how the **pipeline execution engine** is structured after the refactors we just performed. It is intended for future you (and contributors) so you can safely extend or refactor `PipelineExecutor` without breaking the app.

---

## High-Level Flow

The core entrypoint is `PipelineExecutor.run()` in [`ml_builder/core/pipeline.py`](ml_builder/core/pipeline.py). It:

1. Topologically sorts the graph (`_topological_sort`).
2. Iterates over nodes in order.
3. Collects inputs for each node (`_collect_inputs`).
4. Dispatches execution via `_execute_node(instance, inputs, graph)`.
5. Stores outputs in `port_values` and tracks artifacts/metrics.

```mermaid
flowchart TD
  run["PipelineExecutor.run()"]
  topoSort["_topological_sort(graph)"]
  loopNodes["for each node in ordered_nodes"]
  collectInputs["_collect_inputs(...)"]
  execNode["_execute_node(instance, inputs, graph)"]
  storeOutputs["store NodeExecutionResult.outputs into port_values"]

  run --> topoSort --> loopNodes --> collectInputs --> execNode --> storeOutputs
```

---

## Dispatch Layer (O(1) executor lookup)

Instead of a long `if type_name == ...` chain, `_execute_node` now uses a **dispatch map** built at initialization.

Key pieces (in `PipelineExecutor.__init__` and `_register_builtin_executors`):

- `self._executors: Dict[str, Callable[[NodeInstance, Dict[str, Any], GraphModel], NodeExecutionResult | None]]`
  - Maps `type_name` (e.g. `"dataset"`, `"random_forest"`) to a callable with a single internal signature.
- `_register_builtin_executors()` fills this map with wrapper lambdas:
  - Example: `execs["dataset"] = lambda inst, inputs, graph: self._exec_dataset(inst)`
  - Example: `execs["metrics"] = lambda inst, inputs, graph: self._exec_metrics(inputs, inst, graph)`

At runtime, `_execute_node` works like this (simplified):

```python
def _execute_node(self, instance, inputs, graph):
    type_name = instance.definition.type_name

    # SDK nodes
    if is_sdk_node(instance.definition) or type_name.startswith("sdk_"):
        return self._exec_sdk_node(instance, inputs)

    # Built-in nodes via dispatch map
    executor = self._executors.get(type_name)
    if executor is not None:
        return executor(instance, inputs, graph)

    # Unknown node type
    return None
```

This gives **O(1) lookup** for node executors with a single, consistent internal calling convention.

---

## Executor Modules (`pipeline_exec/`)

To avoid a single monolithic file with all executors, we started moving heavy logic into helper modules under `ml_builder/core/pipeline_exec/`:

- [`ml_builder/core/pipeline_exec/__init__.py`](ml_builder/core/pipeline_exec/__init__.py)
  - Marks the package and documents intent: executor helpers used by `PipelineExecutor`.

- [`ml_builder/core/pipeline_exec/data_nodes.py`](ml_builder/core/pipeline_exec/data_nodes.py)
  - Contains pure functions for data-related nodes:
    - `exec_dataset(executor, instance)` – logic for `"dataset"`.
    - `exec_data_cleaner(executor, instance, inputs)` – logic for `"data_cleaner"`.
    - `exec_train_test_split(executor, instance, inputs)` – logic for `"train_test_split"`.
  - These functions accept `executor` so they can use shared state (`datasets`, etc.), but live outside `pipeline.py`.

- [`ml_builder/core/pipeline_exec/model_nodes.py`](ml_builder/core/pipeline_exec/model_nodes.py)
  - Contains pure functions for model-related nodes:
    - `exec_random_forest(executor, instance, inputs)` – logic for `"random_forest"`.
    - `exec_metrics(executor, instance, inputs, graph)` – logic for `"metrics"`.

Inside `PipelineExecutor`, the corresponding methods are now **thin wrappers**:

```python
from .pipeline_exec.data_nodes import exec_dataset, exec_data_cleaner, exec_train_test_split
from .pipeline_exec.model_nodes import exec_random_forest, exec_metrics

class PipelineExecutor:
    ...
    def _exec_dataset(self, instance):
        return exec_dataset(self, instance)

    def _exec_cleaner(self, inputs, instance):
        return exec_data_cleaner(self, instance, inputs)

    def _exec_split(self, instance, inputs):
        return exec_train_test_split(self, instance, inputs)

    def _exec_random_forest(self, instance, inputs):
        return exec_random_forest(self, instance, inputs)

    def _exec_metrics(self, inputs, instance, graph):
        return exec_metrics(self, instance, inputs, graph)
```

This lets us:

- Move logic out of `pipeline.py` without changing external behavior.
- Keep `_execute_node` and the dispatch map stable.
- Refactor or unit-test node executors in isolation later.

Over time, more `_exec_*` families (SVM, logistic/linear regression, control-flow nodes, etc.) can be moved into additional modules (e.g. `model_nodes2.py`, `control_flow_nodes.py`) using the same pattern.

---

## Lazy Imports (Phase E)

To reduce startup time and memory, some heavy or infrequently used libraries are now imported lazily:

- **Data Balancer (`_exec_balancer`)**
  - Imbalanced-learn samplers (`SMOTE`, `ADASYN`, `SMOTETomek`, etc.) are imported **inside** `_exec_balancer()` instead of at the top of the file.
  - They are only loaded when a Data Balancer node actually runs.

- **SVM (`_exec_svm` and default model helper)**
  - `sklearn.svm` (`SVC`, `SVR`) is no longer imported at module load.
  - Instead, it is imported locally:
    - In `_exec_svm()` for CPU SVM training.
    - In the helper that builds default SVM estimators from parameter grids.

These changes keep semantics identical while avoiding unnecessary imports for users who don’t use those nodes.

---

## Smoke / Golden-Run Tests

We added a small UI-independent smoke test runner in [`scripts/pipeline_smoke_tests.py`](scripts/pipeline_smoke_tests.py). It is designed to catch regressions during refactors.

Run it from the project root:

```bash
python -m scripts.pipeline_smoke_tests
```

Currently, it runs two pipelines:

1. **Preprocessing pipeline**
   - `Dataset -> Data Cleaner -> Statistics`
   - Verifies:
     - Basic graph execution
     - Dataframe payload propagation
     - Non-model analysis nodes

2. **Model training pipeline**
   - `Dataset -> Train/Test Split -> Random Forest -> Metrics`
   - Verifies:
     - Model nodes execute without crashing.
     - Metrics node produces outputs based on model predictions.

Both tests use a small synthetic dataset and in-memory `DatasetManager`/`ModelStore` so they are fast and deterministic.

**Recommended practice:** run `python -m scripts.pipeline_smoke_tests` after any change to:

- `ml_builder/core/pipeline.py`
- `ml_builder/core/pipeline_exec/*`

---

## How to Safely Add New Node Types

When adding a new built-in node type:

1. **Define the node** in [`ml_builder/core/nodes.py`](ml_builder/core/nodes.py)
   - Add a `NodeDefinition` with `type_name`, `display_name`, category, ports, etc.

2. **Implement the executor** in `PipelineExecutor`:
   - Option A (simple): add a new `_exec_<name>` method in `pipeline.py` and register it in `_register_builtin_executors()`.
   - Option B (preferred for complex logic): implement a helper in `pipeline_exec/` and make `_exec_<name>` a thin wrapper to that helper.

3. **Register in dispatch map** (`_register_builtin_executors`):

   ```python
   execs["my_new_node"] = lambda inst, inputs, graph: self._exec_my_new_node(inst, inputs)
   ```

4. **Optionally extend smoke tests**
   - Add a small graph that uses the new node to `scripts/pipeline_smoke_tests.py` and assert basic behavior.

This workflow keeps the executor architecture consistent and reduces risk during future refactors.

For **Deep Learning** nodes (architecture, activation config, init & regularization, training strategy), see [DL_NODE_CONTRACT.md](DL_NODE_CONTRACT.md) for the canonical architecture spec contract (`type`, `output_semantics`, `supports_mask`) and validation rules.

---

## Summary

- `PipelineExecutor` now uses a **dispatch map** for O(1) executor lookup.
- Heavy executor logic for core paths (dataset, cleaner, train/test split, random forest, metrics) has been moved into `pipeline_exec/` modules.
- Some heavy imports (imbalanced-learn samplers, `sklearn.svm`) are now **lazy** and only loaded when needed.
- A small smoke test runner (`scripts/pipeline_smoke_tests.py`) provides a practical safety net for further refactors.

Going forward, you can continue moving `_exec_*` methods into `pipeline_exec/` modules and introduce additional lazy imports in small, test-backed steps, without having to rewrite the entire execution engine.

