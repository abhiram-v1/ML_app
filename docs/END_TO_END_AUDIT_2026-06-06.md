# Mielin End-to-End Application Audit

Date: 2026-06-06

## Scope and Method

- Inspected the ML, DL, and Models Workspace registries, executor dispatch, graph serialization, connection editor, properties, persistence, worker lifecycle, model/dataset stores, packaging, and scripting API.
- Analyzed 93 unique user-visible node types and 5 executor-only legacy/orphan types: 98 distinct node/execution types in total.
- Directly exercised 97 registered execution paths with representative tabular, model, visualization, control-flow, and DL fixtures.
- Filled initial fixture gaps with valid image folders, two-input joins, saved-model bundles, and polynomial-regression data.
- Ran targeted malformed-graph, branch, retry, catch, loop, breakpoint, cache, deletion, scoring, and model-save tests.
- Ran the existing pipeline smoke suite, Python compilation, decorator-based custom API execution, and offscreen application reopen tests.

## Test Summary

- Executor sweep: 91/97 completed on the first valid-fixture sweep.
- Initial six errors: four were expected fixture validation failures and passed with complete fixtures; two were genuine node failures (`test_dataset` and `shap_explainer`).
- Models Workspace `synthetic_input`: failed separately as unsupported.
- Existing smoke suite: 1 passed, 1 failed because the test still requests removed node type `data_cleaner`.
- `compileall`: passed.
- Custom `@node` API: parse, dynamic metadata, parameter coercion, DataFrame unwrapping, execution, and payload wrapping passed.
- Startup test:
  - 1 empty ML tab: about 39 MB RSS increase, 0.35 seconds.
  - 30 empty ML tabs: about 488 MB RSS increase, 5.7 seconds.
  - 1 ML + 5 empty DL tabs: about 362 MB RSS increase, 3.0 seconds.
  - 30 ML + 5 DL tabs: about 516 MB RSS increase, 4.8 seconds.

## Findings

### C-01: Restoring many tabs consumes hundreds of MB before any workflow runs

- Component: Project/tab restoration
- Severity: Critical
- References: `ml_builder/ui/main_window.py:479`, `ml_builder/ui/main_window.py:1983`, `ml_builder/ui/pipeline_tab.py:116`, `ml_builder/ui/dl_pipeline_tab.py:36`
- Description: Every saved tab receives a substantial QWidget tree. ML tabs avoid creating the graph scene, but still create a resource monitor, console, splitter, and toolbar. Every DL tab creates its scene, executor, thread pool, monitor, and console immediately.
- Root cause: Lazy loading starts below the tab widget instead of at the tab descriptor level; DL has no lifecycle equivalent to `PipelineTab`.
- Expected: Restore tab names and serialized graphs cheaply, then construct the selected editor only.
- Actual: Thirty empty ML tabs added about 488 MB; five empty DL tabs added about 322 MB over the one-tab baseline.
- Fix:
  1. Load project entries into lightweight `TabDescriptor` objects.
  2. Use a placeholder page for unopened tabs.
  3. Construct toolbar, console, monitor, scene, executor, and thread pool on first activation.
  4. Give `DLPipelineTab` the same active/dormant lifecycle.
  5. Destroy or suspend inactive monitor widgets.
- Risk: Medium. Tab undo, signals, autosave, and chart references must operate on serialized descriptors while a tab is unopened.

### C-02: The execution-result cache does not enforce its memory limit

- Component: Dormant tab result retention/cache
- Severity: Critical
- References: `ml_builder/ui/pipeline_tab.py:522`, `ml_builder/core/memory_cache.py:110`, `ml_builder/core/memory_cache.py:117`, `ml_builder/core/memory_cache.py:188`
- Description: Standard pipeline values are payload dictionaries containing DataFrames. Cache sizing only measures values that directly expose `memory_usage`.
- Root cause: Nested DataFrames are counted as 0.001 MB, and memory-pressure eviction is never connected to process RSS. Dormant tabs also retain `_dormant_port_values`.
- Expected: The 500 MB execution cache limit reflects recursively retained arrays/DataFrames and evicts old results.
- Actual: A 19.07 MB DataFrame inside `{"data": df}` was reported as 0.001 MB.
- Fix:
  1. Recursively size dictionaries, lists, NumPy arrays, tensors, and DataFrames with object-ID deduplication.
  2. Keep one owner for dormant results instead of both tab state and cache.
  3. Reject entries larger than the cache limit.
  4. Trigger `apply_memory_pressure` from sampled RSS thresholds.
  5. Clear results when tabs close or a new run supersedes them.
- Risk: Low to medium. Evicted tabs will need to recompute results.

### H-01: Models Workspace prediction graphs cannot execute

- Nodes: `synthetic_input`, sandbox `saved_model_ref`, prediction output
- Severity: High
- References: `ml_builder/core/nodes.py:1420`, `ml_builder/ui/models_workspace.py:284`, `ml_builder/ui/models_workspace.py:309`, `ml_builder/ui/models_workspace.py:314`, `ml_builder/ui/models_workspace.py:444`
- Description: `Synthetic Dataset` has no executor. The workspace tries to connect it to a `dataframe` input that sandbox `saved_model_ref` does not declare, and tries to use missing node type `prediction_output`.
- Root cause: The workspace graph contract and sandbox registry diverged from the main inference design.
- Expected: Enter rows, load the selected saved model, run prediction, and display results.
- Actual: `Synthetic Dataset` returns `Unsupported node`; attempted workspace connections are silently skipped.
- Fix:
  1. Add a `synthetic_input` executor that builds a validated payload from `schema` and `rows`.
  2. Use the normal `saved_model_ref -> predict -> prediction_results` graph.
  3. Register the exact ports and node types used by the workspace.
  4. Add an end-to-end saved-model prediction test.
- Risk: Medium. Existing saved sandbox graphs need migration.

### H-02: Evaluation Dataset has a dispatch entry but no executor

- Node: `test_dataset` / Evaluation Dataset
- Severity: High
- References: `ml_builder/core/nodes.py:1382`, `ml_builder/core/pipeline.py:302`
- Description: The visible node dispatches to `_exec_test_dataset`, which does not exist.
- Root cause: Registry and dispatcher were added without an implementation or were left behind during refactoring.
- Expected: Load the chosen dataset and emit `test_data`.
- Actual: Immediate `AttributeError`; normal saved-model inference cannot be assembled.
- Fix: Implement dataset lookup and payload generation, or replace this node with the standard Data Source and migrate old graphs.
- Risk: Low.

### H-03: Conditional Branch executes the inactive path

- Node: `branch` / Conditional Branch
- Severity: High
- References: `ml_builder/core/executors/control_flow_exec.py:384`, `ml_builder/core/pipeline.py:535`
- Description: The node emits only the selected output, but the topological executor still schedules nodes connected to the unselected output.
- Root cause: Scheduling has no inactive-edge or branch-skip state.
- Expected: Only the selected branch runs.
- Actual: A true condition still ran the false-path Train/Test Split, which failed with missing input.
- Fix: Mark inactive outgoing edges and recursively skip nodes whose required inputs are inactive, while preserving join semantics.
- Risk: Medium to high. Branch joins and optional inputs need explicit rules.

### H-04: Guarded Step and Retry Policy do not handle failures

- Nodes: `try_catch`, `retry`
- Severity: High
- References: `ml_builder/core/executors/control_flow_exec.py:467`, `ml_builder/core/executors/control_flow_exec.py:489`, `ml_builder/core/pipeline.py:619`
- Description: Both nodes pass already-produced data through. The pipeline aborts at the upstream exception before either node runs.
- Root cause: Error handling was modeled as ordinary downstream dataflow instead of an execution boundary.
- Expected: Catch a protected operation and optionally re-execute it.
- Actual: Upstream failure terminates the pipeline; no catch or retry occurs.
- Fix: Introduce subgraph/task execution boundaries or remove these nodes until the executor supports them.
- Risk: High. Retry idempotency and side effects require a defined execution model.

### H-05: Iterator processes only the first item

- Node: `for_loop` / Iterator
- Severity: High
- References: `ml_builder/core/executors/control_flow_exec.py:422`
- Description: The implementation explicitly selects `items[0]` and index `0`.
- Root cause: Nested/repeated downstream execution is not implemented.
- Expected: Execute the loop body for every item and collect or stream outputs.
- Actual: `[10, 20, 30]` produced only `10, 0`.
- Fix: Implement a loop subgraph boundary with iteration-scoped variables and output aggregation, or hide the node.
- Risk: High. Cancellation, errors, state, and output shape must be specified.

### H-06: Saved graphs are loaded without structural validation

- Component: `GraphModel.from_dict` and topological sorting
- Severity: High
- References: `ml_builder/core/pipeline.py:191`, `ml_builder/core/pipeline.py:208`, `ml_builder/core/pipeline.py:995`
- Description: Unknown node types are silently skipped while their connections remain. Missing nodes and genuine cycles produce the same error.
- Root cause: Deserialization does not validate endpoints, ports, duplicates, types, or migration aliases.
- Expected: Load with a precise migration report or reject malformed graph data before execution.
- Actual: A removed node becomes dangling edges and later reports a misleading cycle.
- Fix: Add schema versioning, node aliases, endpoint/port validation, duplicate detection, and explicit cycle diagnostics.
- Risk: Medium. Old projects need compatibility aliases and user-visible repair choices.

### H-07: Port types and input cardinality are not enforced

- Component: Node editor and input collection
- Severity: High
- References: `ml_builder/ui/node_editor.py:6439`, `ml_builder/core/pipeline.py:930`, `ml_builder/core/pipeline.py:958`
- Description: Any output can connect to any input. Multiple connections to an ordinary port are silently concatenated or converted into a list.
- Root cause: `PortSpec.data_type` is visual metadata only, and all inputs are treated as multi-input.
- Expected: Reject incompatible types and require explicit merge nodes for multi-source data.
- Actual: Invalid ports can be accepted in serialized graphs; multiple datasets may be row-concatenated without user intent.
- Fix: Add compatibility rules, single/multi cardinality, cycle checks at connection time, and runtime assertions.
- Risk: Medium. Existing graphs relying on implicit merging need migration to Combine Datasets.

### H-08: SHAP Analysis fails on current classifier output shapes

- Node: `shap_explainer`
- Severity: High
- References: `ml_builder/core/executors/advanced_ml_exec.py:1262`, `ml_builder/core/executors/advanced_ml_exec.py:1275`
- Description: Newer SHAP versions may return a 3-D ndarray for classifiers. The code handles lists only.
- Root cause: `mean_abs_shap` remains multidimensional and cannot be sorted as scalar feature importance.
- Expected: Normalize binary and multiclass SHAP outputs to one scalar per feature.
- Actual: RandomForestClassifier raised an ambiguous array truth-value error.
- Fix: Detect output rank, select/aggregate the class axis, validate feature-axis length, and use the normalized array for row importance.
- Risk: Low.

### H-09: Linear Regression tuning always uses a removed parameter

- Node: `hyperparameter_tuner`, base model `linear_regression`
- Severity: High
- References: `ml_builder/core/pipeline.py:3034`, `ml_builder/core/pipeline.py:3054`, `ml_builder/core/executors/advanced_ml_exec.py:204`
- Description: The default grid includes `normalize`, removed from current `LinearRegression`.
- Root cause: Obsolete grid plus an unreachable second `linear_regression` branch.
- Expected: Search valid linear-regression or pipeline preprocessing parameters.
- Actual: Grid search fails with `Invalid parameter 'normalize'`.
- Fix: Remove `normalize`, delete the duplicate branch, and use a Pipeline for polynomial/regularized variants.
- Risk: Low to medium because tuned parameter names change.

### H-10: Permanent model deletion always reports failure

- Component: `ModelStore.delete_model`
- Severity: High
- References: `ml_builder/core/model_store.py:263`
- Description: The model directory is removed twice.
- Root cause: Duplicate `model_dir.rmdir()` at lines 273 and 275.
- Expected: Files and directory are deleted once, then UI refreshes.
- Actual: Deletion succeeds physically and then raises `FileNotFoundError`.
- Fix: Remove the second call and add tests for nested files, missing models, and read-only failures.
- Risk: Low.

### H-11: Shipped dependencies do not cover visible nodes

- Nodes: `lightgbm`, `catboost`, `shap_explainer`
- Severity: High
- References: `requirements.txt:1`, `ml_builder.spec:105`, `ml_builder/core/executors/advanced_ml_exec.py:1078`
- Description: These nodes are visible, but their packages are absent from requirements and PyInstaller hidden imports.
- Root cause: Optional runtime imports were exposed as standard palette features without packaging policy.
- Expected: Visible beta features work in a clean install, or clearly install/enable as plugins.
- Actual: A clean environment can expose nodes that always fail.
- Fix: Bundle and test the dependencies, or feature-detect and hide/disable nodes with an install explanation.
- Risk: Medium. Bundling increases installer size considerably.

### M-01: The advertised MSE scorer is invalid

- Nodes: `hyperparameter_tuner`, `cross_validator`
- Severity: Medium
- References: `ml_builder/ui/widgets.py:2575`, `ml_builder/ui/widgets.py:2581`, `ml_builder/core/executors/advanced_ml_exec.py:202`, `ml_builder/core/executors/advanced_ml_exec.py:364`
- Description: UI value `mse` is passed directly to scikit-learn.
- Expected: Use `neg_mean_squared_error` internally while displaying MSE to users.
- Actual: Selecting MSE raises `InvalidParameterError`.
- Fix: Map display names to valid scorer IDs and invert negative-loss scores for display.
- Risk: Low.

### M-02: Several DL settings are ignored before and during normal execution

- Nodes: `dl_training_strategy`, `dl_evaluation_inference`
- Severity: Medium
- References: `ml_builder/ui/widgets.py:2671`, `ml_builder/core/executors/dl_exec.py:751`, `ml_builder/core/executors/dl_exec.py:772`, `ml_builder/core/executors/dl_exec.py:1410`
- Description: Momentum, betas, epsilon, clipping, AMP, and scheduling are read from the global live controller, but the controller is populated only after a property change while training. Evaluation reads only `metrics`; validation split/dataset, prediction mode, and threshold do nothing.
- Expected: Pre-run node values initialize training/evaluation behavior.
- Actual: Many visible controls have no effect in a normal run.
- Fix: Build the initial live config from node properties at run start and implement or remove evaluation controls.
- Risk: Medium, especially for checkpoint compatibility and mixed precision.

### M-03: Data Check ignores the supplied validation rules

- Node: `validate`
- Severity: Medium
- References: `ml_builder/core/executors/io_exec.py:302`
- Description: Any non-empty rules string activates only a null/empty check; the rules are never parsed.
- Expected: Validate the documented schema/rules and route detailed failures.
- Actual: Malformed or unmet rules pass as long as data is non-empty.
- Fix: Define a JSON schema for rules, validate it, and implement each rule with structured errors.
- Risk: Medium because workflows may currently rely on permissive behavior.

### M-04: Model-save and automatic-metric failures are hidden

- Component: Pipeline post-processing
- Severity: Medium
- References: `ml_builder/core/pipeline.py:442`, `ml_builder/core/pipeline.py:820`
- Description: Model-store exceptions are swallowed; metric-generation exceptions return `None`.
- Expected: The pipeline may continue, but users receive a warning and diagnostic.
- Actual: A forced model-store failure still reported node success with no indication that the model was not saved.
- Fix: Add warnings to `ExecutionOutcome`, node status, and debugging console; reserve silent fallback for nonessential visualization only.
- Risk: Low.

### M-05: Stop does not cancel most scikit-learn work promptly

- Component: Worker/executor cancellation
- Severity: Medium
- References: `ml_builder/core/worker.py:31`, `ml_builder/ui/pipeline_tab.py:941`, `ml_builder/core/pipeline.py:535`
- Description: Cancellation is best effort and many estimators run until their current fit completes.
- Expected: Stop prevents later nodes and clearly states when the active estimator cannot be interrupted.
- Actual: The UI says cancellation was requested, but long fits may continue.
- Fix: Check cancellation between nodes and epochs, use cancellable subprocesses for noninterruptible fits, and distinguish “requested” from “stopped”.
- Risk: Medium. Subprocess execution affects model serialization and callbacks.

### M-06: Default Random Search performs no meaningful search

- Node: `random_search`
- Severity: Medium
- References: `ml_builder/ui/widgets.py:2941`, `ml_builder/core/executors/advanced_ml_exec.py:92`
- Description: Required `param_distributions` defaults to `{}`.
- Expected: Provide a model-specific search space or require explicit non-empty distributions.
- Actual: Scikit-learn runs one candidate and warns that the parameter space is smaller than `n_iter`.
- Fix: Reject an empty object or populate safe model-specific defaults and show effective candidate count.
- Risk: Low.

### M-07: Declared output contracts differ from executor outputs

- Nodes: `breakpoint`, `xgboost`, `lightgbm`, `catboost`
- Severity: Medium
- References: `ml_builder/core/nodes.py:163`, `ml_builder/core/executors/io_exec.py:554`, `ml_builder/core/executors/advanced_ml_exec.py:1071`
- Description: Breakpoint advertises `dataframe` but does not emit it for the app's normal payload dictionary. Booster executors emit `predictions`, but their node definitions expose only `model`.
- Expected: Every connectable output is emitted when applicable, and useful emitted outputs are connectable.
- Actual: Breakpoint downstream links can receive nothing; booster predictions are inaccessible in the editor.
- Fix: Align definitions and result keys, and add contract tests for every node/mode.
- Risk: Low.

### M-08: Five implemented node types are unreachable/orphaned

- Nodes: `feature_encoder`, `feature_selector`, `metrics`, `model_comparison`, `polynomial_regression`
- Severity: Medium
- References: `ml_builder/core/pipeline.py:343`, `ml_builder/core/pipeline.py:355`, `ml_builder/core/pipeline.py:400`, `ml_builder/ui/widgets.py:2554`
- Description: Executors and some property schemas exist, but no active registry exposes these node definitions.
- Root cause: Incomplete migrations and retained compatibility code.
- Expected: Register supported nodes or remove dead implementation and schemas.
- Actual: Users cannot create them; old serialized nodes are skipped because the registry cannot resolve them.
- Fix: Decide support status, add complete definitions/tests for supported nodes, and add aliases for legacy projects.
- Risk: Low to medium.

### M-09: Automated workflow coverage is stale and far too narrow

- Component: Test suite
- Severity: Medium
- References: `scripts/pipeline_smoke_tests.py`
- Description: Only two pipeline workflows are covered; one requests removed node `data_cleaner`.
- Expected: Registry-wide contract tests and representative end-to-end workflows.
- Actual: One of two smoke tests fails before testing execution, while major regressions reached the UI.
- Fix: Generate tests from registries, add fixtures per node family, test graph migration, ports, persistence, control flow, models, DL, and sandbox inference in CI.
- Risk: Low.

### M-10: Plot export reports success without creating a file

- Component: Standalone visualization window
- Severity: Medium
- References: `ml_builder/ui/visualization_window.py:1254`
- Description: PNG/SVG/PDF export opens a save dialog and then only displays a success message.
- Expected: Write the selected format and verify the file.
- Actual: No export occurs.
- Fix: Delegate to the rendered widget/export backend, handle unsupported formats, and report actual I/O errors.
- Risk: Low to medium depending on renderer support.

### L-01: Schema Converter exposes a dead Strict Mode property

- Node: `schema_converter`
- Severity: Low
- References: `ml_builder/ui/widgets.py:2425`, `ml_builder/core/executors/dataset_exec.py:410`
- Description: The selector contains only `true`, and execution is always strict without reading the property.
- Fix: Remove the property or implement strict/permissive conversion modes.
- Risk: Low.

### L-02: OpenML profiling performs deprecated and noisy datetime inference

- Component: OpenML metadata parser
- Severity: Low
- References: `ml_builder/core/openml_profile.py:292`
- Description: Arbitrary string samples are parsed with deprecated `infer_datetime_format=True`, producing repeated warnings and per-element dateutil fallback.
- Expected: Quiet, bounded type inference.
- Actual: Profiling emits warning noise and can waste time on ordinary categorical strings.
- Fix: Remove the deprecated argument, gate parsing with a cheap lexical check, and suppress known inference warnings locally.
- Risk: Low.

## Node Classification

### Fully Broken

- `test_dataset`
- `synthetic_input` in Models Workspace
- Models Workspace saved-model prediction chain
- `shap_explainer` for common classifier output shapes

### Partially Functioning or Misleading

- `branch`
- `try_catch`
- `retry`
- `for_loop`
- `breakpoint`
- `hyperparameter_tuner` with Linear Regression
- `cross_validator`/tuner with MSE
- `validate`
- `random_search` with defaults
- `dl_training_strategy`
- `dl_evaluation_inference`

### Dead/Orphaned Implementations

- `feature_encoder`
- `feature_selector`
- `metrics`
- `model_comparison`
- `polynomial_regression`

No persisted user project graph was present inside the workspace, so concrete disconnected nodes in a saved user workflow could not be listed. The engine currently lacks a reliable orphan detector; malformed/dangling connections are covered by H-06.

## Recommended Optimization Order

1. Replace eager project tab construction with descriptor-level lazy loading for both ML and DL.
2. Correct recursive cache accounting and connect eviction to real RSS.
3. Add graph validation and project migration before constructing UI nodes.
4. Repair inference: Models Workspace, Evaluation Dataset, and saved-model prediction.
5. Hide or implement unfinished control-flow nodes.
6. Add registry-driven node contract tests and end-to-end CI.
7. Align packaging with the visible node palette.
8. Remove dead properties, unreachable executors, and false-success paths.

## Overall Assessment

Mielin has a substantial working core: most data preparation, classic models, visualizations, custom scripting, and the basic DL chain execute successfully. It is not yet reliable enough for a public working beta, even with DL labeled under construction. The two critical memory/restoration defects can reproduce the reported reopen crash pattern with empty tabs, while inference, control flow, graph migration, and several production-facing operations contain high-severity failures.

Recommended release status: internal alpha or limited technical preview until all Critical and High findings are resolved and protected by automated tests.
