# C++ Visualization Engine — Phase 1 Dependency Map

**Status:** Phases 2–4 complete. C++ visualization engine and bindings have been removed. Visualization nodes run as no-ops; charts will be reimplemented in Python later. This document is retained as a historical reference.

This document captures the investigation and dependency mapping for removal of the C++ visualization engine. It served as the Phase 1 deliverable and the single source of truth for where and how C++ viz was integrated (prior to removal).

---

## 1. Integration Points (Python)

| Layer | File | Line(s) | Role |
|-------|------|---------|------|
| **Bindings** | `ml_builder/core/cpp_viz_bindings.py` | 33–50, 53–62, 91, 129, 158, 176, 201, 219, 239 | Loads `cpp_viz.pyd` or `import cpp_viz`; exposes `CppVizEngine`, `CPP_VIZ_AVAILABLE`; fallback messages reference `cd cpp_viz && build.bat` |
| **Widget wrapper** | `ml_builder/ui/cpp_viz_widget.py` | 12, 20, 53 | `CppVizWidget` embeds the C++ `QWidget` returned by `CppVizEngine` |
| **Pipeline** | `ml_builder/core/pipeline.py` | 75–82, 4614, 4682, 4727, 4772, 4809, 4860, 4898, 9176 | Optional import of `CppVizEngine`, `CPP_VIZ_AVAILABLE`, `CppVizWidget`; guards in `_exec_scatter_plot`, `_exec_roc_curve`, `_exec_pr_curve`, `_exec_confusion_matrix_plot`, `_exec_feature_distribution`, `_exec_correlation_heatmap`, `_exec_loss_curve`, `_exec_shap_explainer` (raise if not available) |
| **Graph manager** | `ml_builder/core/graph_manager.py` | 292–299, 422, 429, 433, 449, 461 | `_create_widget_from_data()` imports bindings and `CppVizWidget`, uses `CppVizEngine()` to build widgets by type; error messages reference `cd cpp_viz && build.bat` |
| **Visualization window** | `ml_builder/ui/visualization_window.py` | 26, 178, 227, 258, 1405, 1742, 1747 | Imports `CPP_VIZ_AVAILABLE`; `display_graph()` shows warning if not available; comments reference `CppVizWidget` |
| **Widgets (UI)** | `ml_builder/ui/widgets.py` | 5622 | Error message string: "cd cpp_viz && build.bat" |

---

## 2. C++ Source Tree (to be removed in Phase 3)

| Path | Purpose |
|------|---------|
| `cpp_viz/` | Root of C++ viz project |
| `cpp_viz/CMakeLists.txt` | CMake build |
| `cpp_viz/build.bat` | Windows build script; copies `cpp_viz.pyd` to `ml_builder/core/` |
| `cpp_viz/src/bindings/pybind11_module.cpp` | Python module `cpp_viz` |
| `cpp_viz/src/viz_engine.cpp`, `.h` | Viz engine entry |
| `cpp_viz/src/charts/*.cpp`, `*.h` | scatter, roc, pr, confusion_matrix, correlation_heatmap, feature_distribution, loss_curve, modern_chart_* |
| `cpp_viz/src/core/*.cpp`, `*.h` | animation, interaction, renderer, scene_node |
| `cpp_viz/*.md` | ARCHITECTURE, COMPLETION_SUMMARY, IMPLEMENTATION_GUIDE, NEXT_STEPS, REDESIGN_SUMMARY |

---

## 3. Build and Packaging

| Location | Reference |
|----------|-----------|
| `ml_builder.spec` | 105–107: append `cpp_viz.pyd` to `binaries` if present; 136: `ml_builder.core.cpp_viz_bindings` in `hiddenimports` |
| `ml_builder/core/build_cpp_viz.py` | Entire file: `get_cpp_viz_source_files`, `get_cpp_viz_output`, `needs_rebuild`, `build_cpp_viz`, `ensure_cpp_viz_built`; invokes `cpp_viz/build.bat` |
| `.gitignore` | `cpp_viz/build/` |

---

## 4. Runtime Flow

- **Startup**: `main.py` does **not** import or build the C++ module. No eager load.
- **Lazy use**:
  1. Pipeline runs a visualization node (e.g. scatter_plot, roc_curve) → builds `widget_data` dict → calls `graph_manager.add_widget_data(...)` → data stored; no C++ call yet.
  2. User opens Visualization Window and selects a graph → `graph_manager.get_widget(graph_id)` → `_create_widget_from_data()` → imports `CppVizEngine`, `CppVizWidget` → `CppVizEngine().create_*(...)` → C++ runs; widget wrapped in `CppVizWidget` and returned.

So C++ is only invoked when a widget is actually created from stored data (lazy, on demand).

---

## 5. Critical Paths and Coupling

- **Core logic**: Training, metrics, data flow, pipeline orchestration do **not** depend on C++. Only chart *rendering* does.
- **Removal risk**: If C++ is removed without changing behavior first, every execution of a visualization node will raise in the pipeline (due to `if not CPP_VIZ_AVAILABLE or not CppVizEngine`), and `_create_widget_from_data()` would return `None` (or fail on import). Viz window would show nothing or an error when adding a graph.
- **No shared state or init hooks**: No core component relies on C++ viz for initialization or global state. Dependency is limited to “who creates the chart widget.”

---

## 6. Verification Commands (Phase 1)

Run from repo root (`ml_node_app/`):

```bash
# All Python/spec/build references
rg -n "cpp_viz|CppViz|CPP_VIZ|cpp_viz_bindings|CppVizWidget|cpp_viz\.pyd|build_cpp_viz" --glob "*.py" --glob "*.spec" --glob "*.bat" -g "!cpp_viz/" -g "!docs/" -g "!*.plan.md"
```

Or use the script:

```bash
python scripts/verify_cpp_viz_refs.py
```

After Phase 3 removal, the same script should report zero references (or only this doc and the script itself).

---

## 7. Summary Table (Quick Reference)

| Category | Items |
|----------|--------|
| **Python files to modify (Phase 2/3)** | `pipeline.py`, `graph_manager.py`, `visualization_window.py`, `widgets.py` |
| **Python files to delete (Phase 3)** | `cpp_viz_bindings.py`, `cpp_viz_widget.py` |
| **Dir to delete (Phase 3)** | `cpp_viz/` |
| **Build/packaging to update** | `ml_builder.spec` (binaries + hiddenimports), delete `build_cpp_viz.py`, optional `.gitignore` |
| **Viz node exec methods** | `_exec_scatter_plot`, `_exec_roc_curve`, `_exec_pr_curve`, `_exec_confusion_matrix_plot`, `_exec_feature_distribution`, `_exec_correlation_heatmap`, `_exec_loss_curve`, SHAP path in `_exec_shap_explainer` |

Phase 1 complete. Proceed to Phase 2 (decouple: viz nodes no-op, `_create_widget_from_data()` return `None`) then Phase 3 (delete C++ and bindings).
