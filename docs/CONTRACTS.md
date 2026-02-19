# Pipeline contracts (model payload and evaluation nodes)

This document defines the contracts used by model-evaluation visualization nodes (e.g. Confusion Matrix, ROC Curve, Residual Plot) and the Metrics node. Phase 1 of the model-evaluation viz plan locks these down so Phase 2 and 3 can rely on them.

---

## 1. Model payload contract (algorithm / training nodes)

When a **training** node (e.g. Random Forest, Logistic Regression, XGBoost) runs with **train** and **test** inputs (e.g. from Train/Test Split), it must attach the following to the `model` output payload so downstream evaluation nodes can use it **without** a separate test_data connection:

| Field           | Type        | Required for eval | Notes |
|----------------|-------------|-------------------|--------|
| `estimator`    | fitted model| Yes               | Must support `.predict(X)`; for classification ROC/PR also `.predict_proba(X)` where applicable. |
| `X_test`       | array/Frame | Yes               | Test feature matrix used (or to be used) for predictions. |
| `y_true`       | array/Series| Yes               | Ground-truth labels/values for the test set. |
| `y_pred`       | array/Series| Yes               | Model predictions on the test set. |
| `problem_type` | str         | Yes               | One of `"classification"`, `"regression"`, or `"clustering"`. |

**Audit (Phase 1):** All relevant model executors in `pipeline.py` that take train/test inputs have been verified to set `X_test`, `y_true`, `y_pred`, and `problem_type` on the model payload. Exceptions:

- **Saved Model** (loaded model): does not have `X_test`/`y_true`/`y_pred`; evaluation requires an optional **test_data** input.
- **KMeans**: uses `test_X` instead of `X_test` for the test feature matrix; evaluation nodes that need `X_test` can use `model_payload.get("X_test") or model_payload.get("test_X")`.

---

## 2. Evaluation-node contract (inputs and output)

Evaluation nodes (Metrics and the five model-evaluation charts) use this contract:

**Inputs**

- **model** (required): One or more model payloads (as above). For ROC and Precision-Recall, multiple model connections are supported for overlaid curves.
- **test_data** (optional): Dict with at least `"X"` and `"y"`. Used when:
  - The model is a Saved Model (no built-in test results), or
  - The user wants to evaluate on a **different** dataset than the one used at training.

**Output**

- **graph_output** (for viz nodes): A single `plot_spec` dict with:
  - `plot_type` (str)
  - `title` (str)
  - `node_id` (str)
  - Plus type-specific keys (e.g. `matrix`, `curves`, `y_true`, `y_pred`).

When only **model** is connected, evaluation nodes obtain `y_true`, `y_pred`, and (if needed) `X_test` from the model payload via the helper `_get_eval_data_from_model`. When **test_data** is provided, it can override or supply missing data and the helper may call `estimator.predict(X)` to produce `y_pred`.

---

## 3. Plot spec flow (Chart Renderer)

Viz nodes output a single `plot_spec` per execution. When evaluation nodes are connected to the **Chart Renderer** node, their `graph_output` is collected by the Render Node (same as histogram, scatter_plot, etc.) and registered with `GraphManager`. The Chart Renderer tab builds widgets from `plot_spec` via `build_widget_from_spec(plot_type, ...)` in `plot_builders.py`. No change to this flow for the new evaluation charts.
