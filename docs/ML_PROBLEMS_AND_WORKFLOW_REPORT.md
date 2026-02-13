# ML Problems & Workflow Report — Aurora ML Builder

**Purpose:** Deep analysis of the app’s core system, node diversity, and system architecture; detailed end-to-end report on what ML problems the app can solve with existing nodes; matching to professional workflow and comparison.

---

## 1. Core System Architecture

### 1.1 High-Level Architecture

The app is a **visual node-based ML pipeline builder** (Aurora ML Builder) with:

- **UI layer:** PySide6 (Qt); main window, node editor, pipeline tabs, DL tab, visualizations.
- **Core engine:** `ml_builder/core/` — pipeline execution, graph model, node registry, dataset/model management.
- **Execution model:** Directed acyclic graph (DAG); topologically sorted execution; O(1) executor dispatch by `type_name`.
- **Two modes:** Classical ML (default registry) and Deep Learning (DL registry) in a separate tab; shared datasets, separate node sets.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  UI (MainWindow, NodeEditor, PipelineTab, DLPipelineTab, Visualizations)│
├─────────────────────────────────────────────────────────────────────────┤
│  GraphModel (nodes, connections, comment_boxes)                          │
│  NodeRegistry (build_default_registry / build_dl_registry)               │
├─────────────────────────────────────────────────────────────────────────┤
│  PipelineExecutor (dispatch map → _exec_* per type_name)                 │
│  pipeline_exec/ (data_nodes, model_nodes) — extracted executors          │
├─────────────────────────────────────────────────────────────────────────┤
│  DatasetManager | ModelStore | VariableStore | ConfigManager             │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Data Flow

- **Payload shape:** Most data nodes produce/consume a **dataframe payload** (dict with `data`, `target`, `problem_type`, `dataset_id`, `raw_schema`, `preprocessors`, etc.).
- **Train/test:** Split nodes output `train` and `test` payloads (with `X`, `y` where applicable).
- **Models:** Model nodes consume train/test and produce a **model payload** (`estimator`, `X_test`, `y_true`, `y_pred`, `problem_type`, etc.).
- **Types:** Port types include `dataframe`, `model`, `any`, `boolean`, `number`, `graph`, `predictions`, `profiler_findings`, etc.

### 1.3 Node Definition vs Execution

- **Definitions:** `nodes.py` → `NodeDefinition` (type_name, display_name, category, inputs, outputs, optional dynamic ports).
- **Execution:** `pipeline.py` → `_register_builtin_executors()` maps each `type_name` to an `_exec_*` method (or `_exec_sdk_node` for SDK/custom nodes).
- **Custom nodes:** Node SDK (class-based or function-based) and **Python Code** node (inline code, parsed inputs/outputs) extend the palette without changing core engine.

### 1.4 Deep Learning Subsystem

- **Scope (v1):** Fully connected (Dense) networks only; specification-based (graph → compile → train in backend).
- **DL nodes (role-based):** Architecture → Activation Config → Init & Regularization → Training Strategy → Evaluation & Inference.
- **Lives in:** Dedicated DL tab; does not mix with classical ML nodes in the same graph.

---

## 2. Available Nodes — Full Inventory

Nodes are grouped by **category** as in `build_default_registry()` in `nodes.py`. Every listed node has an executor registered in `pipeline.py` unless noted.

### 2.1 Data

| type_name       | display_name | Role |
|-----------------|--------------|------|
| dataset         | Dataset      | Source: selected dataset + optional target column; outputs dataframe payload + schema. |
| data_profiler   | Data Profiler| Profiling/quality; outputs findings + passthrough dataframe. |
| save_dataset    | Save Dataset | Persist dataframe to file. |
| saved_model_ref | Saved Model  | Load saved model + optional dataframe; outputs model + dataframe. |

### 2.2 Processing

| type_name                  | display_name                      | Role |
|----------------------------|-----------------------------------|------|
| data_cleaner               | Data Cleaner                      | Missing value handling (auto/mean/median/mode/drop/constant). |
| train_test_split           | Train/Test Split                  | Stratified split for classification; X/y split when target set. |
| data_split                 | Data Split/Merge                  | Split one input to N outputs or merge N inputs to one (dynamic ports). |
| standard_scaler            | Standard Scaler                   | Scale train/test (fit on train, transform both). |
| data_balancer              | Data Balancer                    | Imbalanced classification (SMOTE, ADASYN, etc.) on train/test. |
| outlier_treatment          | Outlier Treatment                | IQR/capping or removal. |
| distribution_transform     | Distribution Transformation       | Log/Box–Cox etc. for normality. |
| categorical_normalize     | Categorical Value Normalization   | Normalize categorical values. |
| rare_category_consolidation | Rare Category Consolidation       | Bucket rare categories. |
| categorical_encoding       | Categorical Feature Encoding      | One-hot/label/ordinal encoding. |
| feature_scaling            | Feature Scaling and Normalization| MinMax/Robust/MaxAbs scaling. |
| feature_selection         | Feature Selection / Extraction   | Select or extract features (train/test in, train/test out). |
| drop_columns              | Drop Columns                      | Remove columns. |
| select_columns            | Select Columns                    | Keep selected columns. |
| filter_rows               | Filter Rows                       | Filter by expression. |
| group_by                  | Group By                          | Grouping. |
| aggregate                 | Aggregate                         | Aggregation after group. |
| create_column             | Create Column                     | New column from expression. |
| rename_columns            | Rename Columns                    | Rename columns. |
| sort                      | Sort                              | Sort rows. |
| join_merge                | Join/Merge                        | Join two dataframes. |
| pivot                     | Pivot                             | Pivot table. |
| data_validator            | Data Validator                   | Validation report + passthrough dataframe. |

### 2.3 Models (Classical ML)

| type_name           | display_name     | Problem types |
|---------------------|------------------|---------------|
| random_forest       | Random Forest    | Classification, Regression (GPU via cuML if available). |
| svm                 | Support Vector Machine | Classification, Regression. |
| logistic_regression | Logistic Regression    | Classification. |
| linear_regression   | Linear Regression      | Regression (incl. polynomial via degree). |
| gradient_boosting   | Gradient Boosting     | Classification, Regression. |
| adaboost            | AdaBoost               | Classification. |
| knn                 | K-Nearest Neighbors   | Classification, Regression. |
| naive_bayes         | Naive Bayes            | Classification. |
| neural_network       | Neural Network         | Classification, Regression (MLP, sklearn-style). |
| kmeans               | K-Means Clustering     | Clustering (unsupervised). |
| grid_search          | Grid Search            | Hyperparameter search (wraps estimator). |
| random_search        | Random Search          | Randomized hyperparameter search. |
| cross_validation     | Cross Validation       | K-fold CV. |
| stratified_cv        | Stratified CV          | Stratified K-fold. |
| ensemble             | Ensemble               | Voting/Stacking. |
| base_model_selector  | Base Model             | Config for tuner (no train). |
| hyperparameter_tuner | Hyperparameter Tuner   | Tuning with train/test + optional base model config. |
| cross_validator      | Cross Validator        | CV scores for a model + train. |
| xgboost              | XGBoost                | Classification, Regression. |
| lightgbm             | LightGBM               | Classification, Regression. |
| catboost             | CatBoost               | Classification, Regression. |

### 2.4 Outputs & Evaluation

| type_name         | display_name      | Role |
|-------------------|-------------------|------|
| metrics           | Metrics           | Consumes model(s) + optional test_data; classification/regression/clustering metrics. |
| model_comparison  | Model Comparison  | Compare multiple models; optional test data; best model output. |
| prediction_output | Prediction Output | Sink for predictions. |
| prediction_results| Prediction Results| Sink for prediction results. |

### 2.5 Visualization

| type_name             | display_name        | Inputs |
|-----------------------|---------------------|--------|
| scatter_plot          | Scatter Plot        | dataframe. |
| roc_curve            | ROC Curve           | model. |
| pr_curve             | Precision-Recall Curve | model. |
| confusion_matrix_plot| Confusion Matrix    | model. |
| feature_distribution  | Feature Distribution| dataframe. |
| correlation_heatmap   | Correlation Heatmap| dataframe. |
| model_comparison      | Model Comparison    | model(s). |
| loss_curve           | Loss Curve          | model (training history). |
| pred_vs_actual       | Predicted vs Actual | model. |
| residuals_plot       | Residuals Plot     | model. |
| shap_explainer       | SHAP Explainer      | model + dataframe. |

### 2.6 Debugging

| type_name | display_name | Role |
|-----------|--------------|------|
| console   | Console      | Inspect any input; passthrough. |
| log       | Log          | Log data; passthrough. |
| inspect   | Inspect      | Inspect data; passthrough. |
| breakpoint| Breakpoint   | Pause/resume; dynamic N inputs/outputs. |
| extract   | Extract      | Metadata + passthrough. |

### 2.7 Logic & Control Flow

| type_name  | display_name | Role |
|------------|--------------|------|
| expression | Expression   | Evaluate expression on input. |
| branch     | Branch       | Conditional: condition + data → true/false outputs. |
| for_loop   | For Loop     | Iterate over iterator; current_item + index. |

### 2.8 Variables

| type_name        | display_name     | Role |
|------------------|------------------|------|
| get_variable     | Get Variable     | Read from VariableStore. |
| set_variable     | Set Variable     | Write to VariableStore; passthrough. |
| increment_variable | Increment Variable | Increment counter; output value. |

### 2.9 Error Handling

| type_name | display_name | Role |
|-----------|--------------|------|
| try_catch | Try/Catch     | success / error / error_message outputs. |
| retry     | Retry         | Retry logic; output or error. |
| validate  | Validate      | valid_data or error. |

### 2.10 System Integration

| type_name | display_name | Role |
|-----------|--------------|------|
| file_io   | File I/O     | Read/write files. |
| database  | Database     | Source: query → dataframe. |
| api_call  | API Call     | Source: response. |

### 2.11 Custom & Extensibility

| type_name  | display_name | Role |
|------------|--------------|------|
| python_code | Python Code | Inline Python; parsed inputs/outputs; dynamic ports. |
| (SDK nodes) | (Custom)     | Class/function-based nodes via Node SDK; executed by _exec_sdk_node. |

### 2.12 Testing (Pipeline Sinks)

| type_name          | display_name     | Role |
|--------------------|------------------|------|
| test_dataset       | Test Dataset     | Source test data. |
| predict            | Predict          | model + test_data → predictions. |
| prediction_results | Prediction Results | Sink predictions. |

### 2.13 Combine Models

| type_name     | display_name | Role |
|---------------|--------------|------|
| combine_models| Combine Models | Multiple model inputs → single models output (e.g. for Metrics). |

### 2.14 Statistics

| type_name | display_name | Role |
|-----------|--------------|------|
| statistics | Statistics   | dataframe → statistics + passthrough. |

### 2.15 Deep Learning (DL Tab Only)

| type_name             | display_name        | Role |
|-----------------------|---------------------|------|
| dl_architecture       | Architecture        | Structure (layers, sizes); outputs dl_spec. |
| dl_activation_config  | Activation Config   | train + architecture → model_graph. |
| dl_init_regularization| Init & Regularization| model_graph → initialized_model. |
| dl_training_strategy  | Training Strategy   | test + initialized_model → training_config + model. |
| dl_evaluation_inference| Evaluation & Inference | model → evaluation + console_output. |

---

## 3. ML Problem Types the App Can Solve (End-to-End)

Using **only existing node diversity** and **professional-style** pipeline design, the following ML problems are supported end-to-end.

### 3.1 Binary and Multiclass Classification

**Problem:** Predict a discrete label (binary or multi-class).

**Typical workflow (professional):**  
Data → clean → encode → (optional balance) → train/test split → (optional scale/feature selection) → train model(s) → evaluate → compare models → (optional tune) → save/model export.

**App workflow with existing nodes:**

1. **Data:** `dataset` (set target column) → optional `data_profiler` / `data_cleaner`.
2. **Preprocessing:** `categorical_encoding`, `feature_scaling`, optional `data_balancer`, `outlier_treatment`, `feature_selection`.
3. **Split:** `train_test_split` (stratified when target set and classification).
4. **Scale (post-split):** `standard_scaler` (train + test).
5. **Models:** Any of: `logistic_regression`, `random_forest`, `svm`, `knn`, `naive_bayes`, `adaboost`, `gradient_boosting`, `neural_network`, `xgboost`, `lightgbm`, `catboost`.
6. **Tuning:** `grid_search`, `random_search`, or `hyperparameter_tuner` + `base_model_selector`.
7. **Evaluation:** `metrics` (one or multiple models via `combine_models`), `model_comparison`.
8. **Visualization:** `roc_curve`, `pr_curve`, `confusion_matrix_plot`, `shap_explainer`.
9. **Control flow (optional):** `branch`, `for_loop`, variables, `try_catch`, `breakpoint`.

**Coverage vs professional:**  
Full coverage for tabular classification: data prep, encoding, scaling, balancing, splitting, multiple algorithms, hyperparameter search, cross-validation, metrics, ROC/PR/confusion matrix, SHAP, model comparison. Aligns well with standard ML workflow.

### 3.2 Regression

**Problem:** Predict a continuous target.

**Typical workflow:**  
Same as classification up to “train model”; regression models and metrics (MAE, RMSE, R², etc.); residual/loss plots.

**App workflow with existing nodes:**

1. **Data / prep / split / scale:** Same as 3.1 (no balancing needed for regression).
2. **Models:** `linear_regression` (including polynomial via degree), `random_forest`, `svm`, `gradient_boosting`, `knn`, `neural_network`, `xgboost`, `lightgbm`, `catboost`.
3. **Evaluation:** `metrics` (regression metrics).
4. **Visualization:** `pred_vs_actual`, `residuals_plot`, `loss_curve`, `shap_explainer`.

**Coverage:**  
Full tabular regression pipeline; polynomial features via Linear Regression node; residual and prediction plots. Matches common professional regression workflow.

### 3.3 Clustering (Unsupervised)

**Problem:** Group samples without labels (e.g. segment customers).

**Typical workflow:**  
Data → clean → (optional scale/feature selection) → cluster → evaluate (e.g. silhouette).

**App workflow with existing nodes:**

1. **Data:** `dataset` (no target) → `data_cleaner`, optional `feature_scaling`, `feature_selection`.
2. **Model:** `kmeans` (K configurable).
3. **Evaluation:** `metrics` (silhouette when applicable).
4. **Visualization:** `scatter_plot`, `feature_distribution` (e.g. colored by cluster if stored in dataframe via `python_code` or custom node).

**Coverage:**  
Clustering is supported; silhouette in metrics. For rich visualizations (e.g. scatter colored by cluster), a small `python_code` or custom SDK node may be used to attach cluster labels to the dataframe. Core clustering workflow is covered.

### 3.4 Imbalanced Classification

**Problem:** One or more classes are rare; need sampling or weighting.

**Typical workflow:**  
Same as classification, with resampling (SMOTE, etc.) or class weight on train only.

**App workflow with existing nodes:**

1. **Split first:** `train_test_split`.
2. **Balance train (and optionally align test):** `data_balancer` (SMOTE, ADASYN, etc.) on train/test.
3. **Then:** scale, model, metrics, ROC/PR.

**Coverage:**  
`data_balancer` implements common resampling strategies. Fits professional practice (resample only training data).

### 3.5 Model Selection and Hyperparameter Tuning

**Problem:** Choose algorithm and hyperparameters systematically.

**App workflow with existing nodes:**

- **Grid / random search:** `grid_search`, `random_search` (train/test in → best model out).
- **Structured tuner:** `base_model_selector` → `hyperparameter_tuner` (train, test, model_config).
- **Cross-validation:** `cross_validation`, `stratified_cv` for evaluation; `cross_validator` for CV scores of a given model.
- **Comparison:** `model_comparison` (multiple models + optional test data).

**Coverage:**  
Aligned with professional tuning workflows: grid/random search, dedicated tuner, stratified CV for classification, model comparison.

### 3.6 Ensembles

**Problem:** Combine multiple base models (voting/stacking).

**App workflow with existing nodes:**

- **Ensemble node:** `ensemble` (train/test → single model).
- **Multi-model metrics:** Multiple model nodes → `combine_models` → `metrics` or `model_comparison`.

**Coverage:**  
Explicit ensemble node plus multi-model evaluation; sufficient for standard ensemble workflows.

### 3.7 Feature Engineering and Selection

**Problem:** Improve signals and reduce dimensionality.

**App workflow with existing nodes:**

- **Encoding:** `categorical_encoding`, `categorical_normalize`, `rare_category_consolidation`.
- **Scaling:** `feature_scaling`, `standard_scaler`.
- **Transformations:** `distribution_transform`, `outlier_treatment`.
- **Selection:** `feature_selection` (train/test in/out).
- **Structure:** `select_columns`, `drop_columns`, `create_column`, `filter_rows`, `join_merge`, `pivot`, `group_by`, `aggregate`.
- **Interpretability:** `shap_explainer`.

**Coverage:**  
Broad feature-engineering and selection support; SHAP for interpretability. Professional-grade for tabular pipelines.

### 3.8 Deep Learning (Fully Connected)

**Problem:** Train MLPs for classification or regression.

**App workflow with existing nodes (DL tab):**

1. **Data:** `dataset` → `train_test_split` (and any DL-compatible prep nodes in that tab).
2. **Architecture:** `dl_architecture` (layers, sizes).
3. **Activation:** `dl_activation_config` (train + architecture).
4. **Init/regularization:** `dl_init_regularization`.
5. **Training:** `dl_training_strategy` (test + initialized model → config + model).
6. **Evaluation:** `dl_evaluation_inference`.

**Coverage:**  
Structured, role-based DL pipeline for MLPs; no CNNs/RNNs/transformers in v1. Matches the documented DL scope.

### 3.9 Inference and Deployment-Oriented Pipelines

**Problem:** Load saved model and run predictions on new data.

**App workflow with existing nodes:**

1. **Model:** `saved_model_ref` (load from store).
2. **Data:** `test_dataset` or `dataset` / `database` / `api_call`.
3. **Predict:** `predict` (model + test_data → predictions).
4. **Sink:** `prediction_output` or `prediction_results`.

**Coverage:**  
Clear path for “load model → get data → predict → output.” Good for testing inference and simple deployment flows.

### 3.10 Data Quality and Validation

**Problem:** Profile data, validate schema/quality, clean.

**App workflow with existing nodes:**

- **Profile:** `data_profiler` (findings + dataframe).
- **Validate:** `data_validator` (report + passthrough).
- **Clean:** `data_cleaner`, `outlier_treatment`, `categorical_normalize`, etc.

**Coverage:**  
Supports profiling and validation as part of a professional data-prep pipeline.

### 3.11 Debugging and Observability

**Problem:** Inspect intermediate data, pause execution, handle errors.

**App workflow with existing nodes:**

- **Inspect:** `console`, `log`, `inspect`, `extract`.
- **Pause:** `breakpoint` (dynamic ports).
- **Control:** `branch`, `for_loop`, variables.
- **Errors:** `try_catch`, `retry`, `validate`.

**Coverage:**  
Rich debugging and control flow; matches expectations for a visual pipeline tool.

---

## 4. Professional Workflow vs App Capabilities

### 4.1 Standard ML Lifecycle (CRISP-DM / similar)

| Phase              | Professional practice              | App support (existing nodes) |
|--------------------|------------------------------------|-------------------------------|
| Business understanding | —                          | No dedicated node (use comments / logic). |
| Data understanding | Profiling, EDA, validation         | **Data Profiler**, **Statistics**, **Data Validator**, **Feature Distribution**, **Correlation Heatmap**. |
| Data preparation   | Ingest, clean, encode, scale, split | **Dataset**, **Data Cleaner**, **Train/Test Split**, **Data Split/Merge**, encoders, **Standard Scaler**, **Feature Scaling**, **Data Balancer**, **Join/Merge**, **Filter Rows**, etc. |
| Modeling            | Algorithm choice, train, tune      | Many model nodes, **Grid Search**, **Random Search**, **Hyperparameter Tuner**, **Ensemble**, **Cross Validation**, **Stratified CV**. |
| Evaluation          | Metrics, curves, comparison       | **Metrics**, **Model Comparison**, **ROC/PR/Confusion Matrix**, **Pred vs Actual**, **Residuals**, **SHAP**. |
| Deployment          | Export model, serve, monitor       | **Saved Model**, **Predict**, **Prediction Output**; **File I/O**, **Database**, **API Call** for I/O. |

The app covers the **data → prepare → model → evaluate** core and basic **inference/deployment** flows; “business understanding” is out of scope for nodes (handled by user/commenting).

### 4.2 Comparison Summary

- **Classification (binary/multiclass):** Fully supported; matches professional workflow including imbalance handling, tuning, and evaluation.
- **Regression:** Fully supported; polynomial and residual analysis available.
- **Clustering:** Supported; evaluation (e.g. silhouette) and optional custom/SDK node for cluster visualization.
- **Feature engineering & selection:** Strong; encoding, scaling, transforms, selection, SHAP.
- **Hyperparameter tuning & CV:** Strong; grid, random, tuner, stratified CV, model comparison.
- **Deep learning:** MLP-only, role-based pipeline in DL tab; no vision/NLP-specific blocks in v1.
- **Inference/deployment:** Load model, run Predict, output; I/O nodes for files/DB/API.
- **Extensibility:** **Python Code** node and **Node SDK** (class/function nodes) allow custom algorithms and data ops without changing core engine.

### 4.3 Gaps and Limitations (by design or v1 scope)

- **Time series:** No dedicated nodes (e.g. lags, rolling stats, temporal split); could be approximated with **Python Code** or custom nodes.
- **NLP:** No built-in text nodes (TF-IDF, embeddings); same workaround.
- **Computer vision:** No CNN nodes; DL is MLP-only.
- **AutoML:** No single “AutoML” node; user composes tuning + model comparison.
- **Feature encoder/selector naming:** Executors reference `feature_encoder` / `feature_selector`; in `nodes.py` the main definition is **feature_selection**. If those executor names are legacy aliases, consider aligning names for clarity.

---

## 5. Conclusion

- **Core system:** Clear separation of UI, graph model, node registry, and executor dispatch; classical ML and DL (MLP) coexist with shared data, separate node sets.
- **Node diversity:** Large set of **Data**, **Processing**, **Models**, **Outputs**, **Visualization**, **Debugging**, **Logic**, **Variables**, **Error Handling**, and **System Integration** nodes, plus **Python Code** and **SDK** for extension.
- **ML problems solvable end-to-end with existing nodes:**  
  **Binary/multiclass classification**, **regression**, **clustering**, **imbalanced classification**, **model selection and hyperparameter tuning**, **ensembles**, **feature engineering and selection**, **MLP deep learning**, **inference/deployment-style pipelines**, **data quality/validation**, and **debugging/observability**.
- **Professional workflow:** The app aligns well with standard ML lifecycle (data understanding → preparation → modeling → evaluation → basic deployment) and supports professional practices (stratified split, resampling, CV, tuning, metrics, SHAP, model comparison).
- **Limitations:** Time series, NLP, and computer vision are not first-class in the node set; they are candidates for custom nodes or future built-in nodes.

This report is based on the codebase as of the analysis date (node definitions in `nodes.py`, executor registration in `pipeline.py`, and architecture docs in `docs/` and `Deep_Learning_architecture.md`).
