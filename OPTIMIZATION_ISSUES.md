# Pipeline Optimization Issues

## Overview
This document identifies performance and optimization issues in the pipeline execution system. These issues don't cause functional problems but can impact performance, especially for ML workloads.

---

## 1. Linear Node Execution Lookup (O(n) Complexity)  ✅ **Implemented**

**Location:** `ml_builder/core/pipeline.py` - `_execute_node()` method (lines 721-903)

**Issue:**
- Uses a chain of 70+ `if type_name ==` statements
- Python evaluates each condition sequentially until a match is found
- For each node execution, this creates O(n) lookup time

**Impact:**
- Wasted CPU cycles on every node execution
- Becomes more noticeable with frequent node executions
- Unnecessary overhead in tight execution loops

**Previous Pattern (before refactor):**
```python
if type_name == "dataset":
    return self._exec_dataset(instance)
if type_name == "test_dataset":
    return self._exec_test_dataset(instance)
# ... 70+ more if statements
```

**Current State (2026):**
- `_execute_node()` now uses an executor dispatch map:
  - `self._executors: Dict[str, Callable[[NodeInstance, Dict[str, Any], GraphModel], NodeExecutionResult | None]]`
  - Populated in `_register_builtin_executors()` during `PipelineExecutor.__init__`.
- Lookup is **O(1)** and centralized.
- Behavior is preserved via small wrapper lambdas that adapt to existing `_exec_*` signatures.

**Result:**
- Quick win implemented and verified via `scripts/pipeline_smoke_tests.py`.

---

## 2. Eager Import of All Libraries  🚧 **Partially Improved**

**Location:** `ml_builder/core/pipeline.py` - Top of file (lines 1-110)

**Issue (original):**
- All sklearn, imblearn, and other ML libraries imported at module load time.
- Libraries loaded even if only one node type is used in a pipeline.
- Heavy dependencies (xgboost, lightgbm, catboost) imported eagerly.

**Impact:**
- Slower application startup time
- Higher memory footprint
- Unnecessary dependency loading

**Good Practice Found:**
- XGBoost, LightGBM, CatBoost already use lazy imports (inside functions).
- As of 2026, several additional imports are now lazy:
  - Imbalanced-learn samplers used by `Data Balancer` are imported **inside** `_exec_balancer()`.
  - `sklearn.svm` (SVC/SVR) is imported **inside** `_exec_svm()` and SVM default-model helper.

**Remaining Work:**
- Many sklearn families (e.g. some model types, feature selection tools) are still imported at module load.
- Further incremental work can move those into per-node helpers or executor modules.

---

## 3. Monolithic File Structure  🚧 **Partially Improved**

**Location:** `ml_builder/core/pipeline.py` (6,177 lines)

**Issue (original):**
- Single massive file containing all node execution logic.
- All node types, preprocessing, models, visualizations in one file.
- Difficult to maintain and navigate.

**Impact:**
- Slower module import time
- Higher memory usage during import
- Code maintainability challenges

**Current State (2026):**
- Introduced a **strangler** refactor approach:
  - `PipelineExecutor` now uses a dispatch map instead of an if-chain.
  - New `ml_builder/core/pipeline_exec/` package added:
    - `data_nodes.py` (dataset, data_cleaner, train_test_split helpers).
    - `model_nodes.py` (random_forest, metrics helpers).
  - `PipelineExecutor` methods delegate to these helpers, keeping signatures and behavior stable.
- Verified with UI-independent smoke tests in `scripts/pipeline_smoke_tests.py`.

**Remaining Work:**
- Gradually move more `_exec_*` families (SVM, logistic/linear regression, control-flow, etc.) into `pipeline_exec/` modules.
- Avoid big-bang rewrites; continue with small, test-backed moves.

---

## 4. No Caching/Memoization

**Location:** Throughout `pipeline.py`

**Issue:**
- Repeated computations not cached
- Data preparation functions called multiple times with same inputs
- No memoization for expensive operations

**Impact:**
- Redundant computations in complex pipelines
- Unnecessary CPU cycles for repeated operations

**Example:**
- `_prepare_model_data()` may process same data multiple times
- Encoding/transformation operations repeated unnecessarily

**Recommended Solution:**
- Add `@lru_cache` decorator for expensive, pure functions
- Cache data preparation results when inputs are identical

---

## 5. Code Duplication in Model Nodes

**Location:** Model execution functions (lines 2290-6000+)

**Issue:**
- Similar patterns repeated across all model training functions
- Random Forest, SVM, Logistic Regression, etc. share common logic
- Duplicated data preparation, model saving, result formatting

**Impact:**
- Larger codebase
- More maintenance overhead
- Potential for inconsistent behavior

**Recommended Solution:**
- Extract common model training logic into shared methods
- Create generic sklearn model trainer function
- Reduce code duplication while maintaining flexibility

---

## 6. Redundant Set Creation in Loops

**Location:** `pipeline.py` - `run()` method (lines 412-416)

**Issue:**
- `model_types` set recreated on every loop iteration
- Should be a class constant

**Impact:**
- Minor performance overhead
- Unnecessary object creation

**Quick Fix:**
- Move to class-level constant: `PipelineExecutor.MODEL_NODE_TYPES`

---

## Priority Recommendations

### High Priority (Quick Wins)
1. **Dictionary Dispatch Pattern** – ✅ Implemented (dispatch map in `PipelineExecutor`).
2. **Lazy Import Heavy Libraries** – 🚧 Partially done (XGBoost/LightGBM/CatBoost, imblearn samplers, SVC/SVR).

### Medium Priority (Moderate Effort)
3. **Extract Common Model Logic** – ⏳ Still to do.
4. **Add Caching** – ⏳ Still to do.

### Low Priority (Future Consideration)
5. **File Structure Refactoring** – 🚧 Started (executor modules in `pipeline_exec/`).
6. **Move Constants to Class Level** – ⏳ Still to do.

---

## Notes

- These optimizations are **not critical** for functionality
- ML operations are inherently slower, so framework overhead is less noticeable
- Refactoring the monolithic file structure would require significant time and risk
- Quick wins (dictionary dispatch, lazy imports) can be implemented with minimal risk
- Current implementation works fine for typical computer resources

---

**Last Updated:** 2026
**Status:** Partially implemented (dispatch map, smoke tests, initial lazy imports, early modularization). Further optimizations tracked above.

